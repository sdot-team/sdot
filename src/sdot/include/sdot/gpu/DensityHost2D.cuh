#pragma once

// =====================================================================================
// THE DENSITY OF A CARD SOLVE, ON THE HOST SIDE: what `Newton2D.cuh::solve` holds for the density of its cells
// ( `Density2D.cuh` ), and how it changes along the WIDTH CONTINUATION ( `sdotplan/Continuation.h`: the density convolved by a
// gaussian of width `s`, from wide to zero ). One class per kind, the same four things:
//
//   prepare( queue, allocator, in )   the buffers, taken once from the call's pool, and the density as given ( `s = 0` )
//   at( queue, s, moments )           the density at width `s` ( `moments`: with what the moments read too )
//   dev                               what the cells read ( `Problem::dens` )
//   min_scale / possible              `Convolved< Dist >::min_scale` / `possible`, for the stages
//
// THE SAME CONVOLUTION AS THE CPU's ( `sdotplan/convolved/*.h` ), so that the same `Tuning` gives the same stages:
//
//   * an image: its values blurred on its grid, a separable gaussian of `s / step` pixels per axis, truncated at four
//     standard deviations and renormalized at the edge ( axis 0 then axis 1, each output pixel the same sum, in the same
//     order, as `Convolved< Image >::at` ), then the prefix sums of the rows ( `DensImage` );
//   * gaussians: their widths `sqrt( sigma^2 + s^2 )`, nothing else;
//   * an image of degree 1: no stages;
//   * a mesh: the CPU's path toward its convex envelope ( `sdotplan/convolved/MeshPath.h`: host code, run on host copies of its
//     buffers; a stage uploads its values, and the union with the envelope once );
//   * a constant: nothing ( the stages, if any, solve the same problem: an `Image` of equal values on the CPU convolves to
//     itself ).
// =====================================================================================

#include "Reduce.cuh"
#include "Density3D.cuh"
#include "../GaussianTree.h"
#include "../sdotplan/convolved/MeshPath.h"
#include <algorithm>
#include <cmath>
#include <optional>
#include <vector>

namespace sdot::gpu2d {

// ---- what the call hands over ( the generated handler builds one of these around its tensors ) ----------------------------

/// an image: its values flattened `j * nx + i` ( `i` along x ), its geometry in the solver's options
template<class Vals>
struct ImageIn { const Vals &values; };
template<class Vals>
ImageIn<Vals> image_in( const Vals &values ) { return { values }; }

/// an image of degree 1, 2 or 3: its knots `[ nx + 1 + ny + 1 ]` ( from its corner: `kx[ 0 ] = ky[ 0 ] = 0` ), its Bernstein coefficients
/// `[ nx * ny * ( P + 1 )^2 ]` ( `( i * ny + j ) ( P + 1 )^2 + a ( P + 1 ) + b` ), its corner, its degree and its size in the solver's options
/// ( `img_x0`, `img_y0`, `img_hx` = `P`, `img_nx`, `img_ny` )
template<class K,class C>
struct Image1In { const K &knots; const C &coeffs; };
template<class K,class C>
Image1In<K,C> image1_in( const K &knots, const C &coeffs ) { return { knots, coeffs }; }

/// gaussians: centres `[ nb, 2 ]`, widths `[ nb ]`, masses `[ nb ]`
template<class P,class S,class M>
struct GaussIn { const P &pos; const S &sigma; const M &mass; };
template<class P,class S,class M>
GaussIn<P,S,M> gauss_in( const P &pos, const S &sigma, const M &mass ) { return { pos, sigma, mass }; }

/// a mesh: nodes `[ nn, 2 ]`, values `[ ne, 3 ]` ( DG1, per corner ), triangles `[ ne, 3 ]`, gradients `[ ne, 6 ]`, the hierarchy `[ nb, 2 ]`
/// twice and `[ nb, 4 ]`, its convex envelope packed ( `envelope_data`, `sdotplan/convolved/MeshPath.h::MeshEnvelope` )
template<class N,class V,class T,class G,class L,class H,class K,class EV>
struct MeshIn { const N &nodes; const V &values; const T &tri; const G &grad; const L &lo; const H &hi; const K &links; const EV &env; };
template<class N,class V,class T,class G,class L,class H,class K,class EV>
MeshIn<N,V,T,G,L,H,K,EV> mesh_in( const N &nodes, const V &values, const T &tri, const G &grad, const L &lo, const H &hi, const K &links, const EV &env ) {
    return { nodes, values, tri, grad, lo, hi, links, env };
}

/// a tetrahedral mesh ( 3D, `Density3D.cuh::DensMesh3` ): the same tensors, `[ ne, 4 ]`, gradients `[ ne, 12 ]`, boxes `[ nb, 3 ]`
template<class N,class V,class T,class G,class L,class H,class K,class EV>
struct Mesh3In { const N &nodes; const V &values; const T &tri; const G &grad; const L &lo; const H &hi; const K &links; const EV &env; };
template<class N,class V,class T,class G,class L,class H,class K,class EV>
Mesh3In<N,V,T,G,L,H,K,EV> mesh3_in( const N &nodes, const V &values, const T &tet, const G &grad, const L &lo, const H &hi, const K &links, const EV &env ) {
    return { nodes, values, tet, grad, lo, hi, links, env };
}

/// gaussians in 3D ( `Density3D.cuh::DensGauss3` ): centres `[ nb, 3 ]`, widths `[ nb ]`, masses `[ nb ]`
template<class P,class S,class M>
struct Gauss3In { const P &pos; const S &sigma; const M &mass; };
template<class P,class S,class M>
Gauss3In<P,S,M> gauss3_in( const P &pos, const S &sigma, const M &mass ) { return { pos, sigma, mass }; }

template<class T> struct IsImageIn : std::false_type {};
template<class V> struct IsImageIn<ImageIn<V>> : std::true_type {};
template<class T> struct IsGaussIn : std::false_type {};
template<class P,class S,class M> struct IsGaussIn<GaussIn<P,S,M>> : std::true_type {};

// ---- the kernels ----------------------------------------------------------------------------------------------------------

template<class TF>
__global__ void __launch_bounds__( BLOCK ) gather_doubles( SI n, Strided<TF,1> src, double *dst ) {
    const SI k = SI( blockIdx.x ) * BLOCK + threadIdx.x;
    if ( k < n ) dst[ k ] = double( src( k ) );
}

/// any strided matrix `[ rows, cols ]` as a flat buffer of `T`, row by row
template<class TS,class T>
__global__ void __launch_bounds__( BLOCK ) gather_matrix( SI rows, SI cols, Strided<TS,2> src, T *dst ) {
    const SI k = SI( blockIdx.x ) * BLOCK + threadIdx.x;
    if ( k < rows * cols ) dst[ k ] = T( src( k / cols, k % cols ) );
}

/// ... and the two columns of a matrix `[ rows, 2 ]` apart
template<class TS>
__global__ void __launch_bounds__( BLOCK ) gather_columns2( SI rows, Strided<TS,2> src, double *c0, double *c1 ) {
    const SI k = SI( blockIdx.x ) * BLOCK + threadIdx.x;
    if ( k < rows ) { c0[ k ] = double( src( k, 0 ) ); c1[ k ] = double( src( k, 1 ) ); }
}

template<class TF>
__global__ void __launch_bounds__( BLOCK ) gather_centres( SI n, Strided<TF,2> src, double *cx, double *cy ) {
    const SI k = SI( blockIdx.x ) * BLOCK + threadIdx.x;
    if ( k < n ) { cx[ k ] = double( src( k, 0 ) ); cy[ k ] = double( src( k, 1 ) ); }
}

/// `s_eff = sqrt( sigma^2 + s^2 )` ( `SumOfGaussians::sigma_of` ), `sigma` at `s = 0`
__global__ void __launch_bounds__( BLOCK ) gauss_widths( SI n, const double *sigma, double s, double *out ) {
    const SI k = SI( blockIdx.x ) * BLOCK + threadIdx.x;
    if ( k < n ) out[ k ] = s > 0 ? sqrt( sigma[ k ] * sigma[ k ] + s * s ) : sigma[ k ];
}

/// the filter's taps `exp( -k^2 / 2 sp^2 )`, `k` in `[ -r, r ]` ( `Convolved< Image >::at` )
__global__ void __launch_bounds__( BLOCK ) blur_taps( SI r, double sp, double *ker ) {
    const SI q = SI( blockIdx.x ) * BLOCK + threadIdx.x;
    if ( q <= 2 * r ) {
        const double k = double( q - r );
        ker[ q ] = exp( -0.5 * ( k * k ) / ( sp * sp ) );
    }
}

/// the sum of the taps that fall inside the axis, per position along it ( the renormalization at the edge )
__global__ void __launch_bounds__( BLOCK ) blur_norms( SI len, SI r, const double *ker, double *wsum ) {
    const SI p = SI( blockIdx.x ) * BLOCK + threadIdx.x;
    if ( p >= len )
        return;
    const SI lo = -r > -p ? -r : -p, hi = r < len - 1 - p ? r : len - 1 - p;
    double s = 0;
    for ( SI k = lo; k <= hi; ++k ) s += ker[ k + r ];
    wsum[ p ] = s;
}

/// a flat buffer of doubles, read like the input ( `Strided` )
struct FlatDoubles {
    const double *p;
    __device__ __forceinline__ double operator()( SI k ) const { return p[ k ]; }
};

/// one axis of the separable filter: `dst = sum_k ker src( . + k ) / wsum`, in the order of the CPU's loop ( `src`: the
/// input as given, or the other axis's output )
template<class Src>
__global__ void __launch_bounds__( BLOCK ) blur_axis( SI nx, SI ny, int axis, SI r, const double *ker, const double *wsum, Src src, double *dst ) {
    const SI flat = SI( blockIdx.x ) * BLOCK + threadIdx.x;
    if ( flat >= nx * ny )
        return;
    const SI i = flat % nx, j = flat / nx;
    const SI p = axis ? j : i, len = axis ? ny : nx, stride = axis ? nx : 1;
    const SI lo = -r > -p ? -r : -p, hi = r < len - 1 - p ? r : len - 1 - p;
    double s = 0;
    for ( SI k = lo; k <= hi; ++k ) s += ker[ k + r ] * double( src( flat + k * stride ) );
    dst[ flat ] = s / wsum[ p ];
}

/// the prefix sums of the rows ( one thread per row ): `s0` always, `s1` / `s2` for the moments ( `DensImage` )
__global__ void __launch_bounds__( BLOCK ) image_prefix( SI nx, SI ny, double hx, const double *v, double *s0, double *s1, double *s2 ) {
    const SI j = SI( blockIdx.x ) * BLOCK + threadIdx.x;
    if ( j >= ny )
        return;
    double a0 = 0, a1 = 0, a2 = 0;
    const double h2 = hx * hx, h3 = h2 * hx;
    for ( SI i = 0; i < nx; ++i ) {
        const SI o = j * ( nx + 1 ) + i;
        const double vv = v[ j * nx + i ], di = double( i );
        s0[ o ] = a0;
        a0 += vv * hx;
        if ( s1 ) {
            s1[ o ] = a1;
            s2[ o ] = a2;
            a1 += vv * h2 * ( 2 * di + 1 ) * 0.5;
            a2 += vv * h3 * ( 3 * di * di + 3 * di + 1 ) / 3;
        }
    }
    s0[ j * ( nx + 1 ) + nx ] = a0;
    if ( s1 ) { s1[ j * ( nx + 1 ) + nx ] = a1; s2[ j * ( nx + 1 ) + nx ] = a2; }
}

/// the prefixes of the rows of an image of degree 1 ( one thread per row, `Density2D.cuh::image1_prefix_row` )
__global__ void __launch_bounds__( BLOCK ) image1_prefix( SI nx, SI ny, const double *kx, const double *c, double *p, int deg ) {
    const SI j = SI( blockIdx.x ) * BLOCK + threadIdx.x;
    if ( j < ny )
        image1_prefix_row( nx, ny, j, kx, c, p, deg );
}

// ---- the kinds ----------------------------------------------------------------------------------------------------

/// a constant: nothing changes with `s`. `possible` and `min_scale` are the CPU's for the distribution it came from ( an
/// `Image` of equal values convolves, no distribution does not: the solver's options say which )
struct ConstDensityHost {
    using Dev = DensConst;
    Dev    dev{};
    bool   possible = false;
    double scale = 0;
    double min_scale( const CudaQueue & ) const { return scale; }
    void   at( const CudaQueue &, double, bool ) {}
};

/// an image ( see the header ): `geom` = `x0, y0, hx, hy, nx, ny`. Four doubles per pixel: the density at the current width
/// `v` and the three prefix sums ( `s1` is the blur's scratch between the two axes: the prefix sums come after ). The input
/// is read where it is, at each width ( the continuation goes from wide to sharp: each stage starts again from it ). `v` is
/// kept rather than taken from the differences of `s0`: a zero pixel stays an exact zero ( the laplacian's facets ).
template<class TFV>
struct ImageDensityHost {
    using Dev = DensImage;
    Dev     dev{};
    static constexpr bool possible = true;
    SI      nx = 0, ny = 0;
    double  x0 = 0, y0 = 0, hx = 1, hy = 1;
    Strided<TFV,1> src{};
    double *v = nullptr, *s0 = nullptr, *s1 = nullptr, *s2 = nullptr, *ker = nullptr, *wsum = nullptr;
    double  cur = -1;                                    ///< the width of what `v` holds ( -1: nothing yet )
    bool    cur_moments = false;

    template<class In>
    bool prepare( const CudaQueue &, auto &allocator, const In &in, const double *geom ) {
        x0 = geom[ 0 ]; y0 = geom[ 1 ]; hx = geom[ 2 ]; hy = geom[ 3 ];
        nx = SI( geom[ 4 ] ); ny = SI( geom[ 5 ] );
        const SI np = nx * ny, nt = ( nx + 1 ) * ny;
        auto vec = [&]( SI m ) { return static_cast<double *>( take( allocator, SI( sizeof( double ) ) * std::max<SI>( m, 1 ) ) ); };
        v = vec( np );
        s0 = vec( nt ); s1 = vec( nt ); s2 = vec( nt );
        const SI kmax = 2 * std::max( nx, ny ) + 1;
        ker = vec( kmax ); wsum = vec( std::max( nx, ny ) );
        src = strided( in.values );
        return v && s0 && s1 && s2 && ker && wsum;
    }

    /// `Convolved< Image >::step( a ) / 4`, the smallest
    double min_scale( const CudaQueue & ) const { return std::min( hx, hy ) / 4; }

    void at( const CudaQueue &queue, double s, bool moments ) {
        bool tables = false;
        if ( s != cur ) {
            const SI np = nx * ny;
            // the axes that blur ( axis 0 first, as the CPU )
            int axes[ 2 ], na = 0;
            double sps[ 2 ];
            for ( int a = 0; a < 2; ++a ) {
                const double sp = s > 0 ? s / ( a ? hy : hx ) : 0;
                if ( sp > 1e-3 ) { sps[ na ] = sp; axes[ na++ ] = a; }
            }
            if ( na == 0 )
                launch_kernel( queue, &gather_doubles<TFV>, blocks_for( np ), BLOCK, 0, np, src, v );
            for ( int q = 0; q < na; ++q ) {
                const int a = axes[ q ];
                const SI len = a ? ny : nx;
                const SI r = std::min<SI>( SI( std::ceil( 4 * sps[ q ] ) ), len );
                double *dst = q + 1 == na ? v : s1;
                launch_kernel( queue, &blur_taps, blocks_for( 2 * r + 1 ), BLOCK, 0, r, sps[ q ], ker );
                launch_kernel( queue, &blur_norms, blocks_for( len ), BLOCK, 0, len, r, ( const double * ) ker, wsum );
                if ( q == 0 )
                    launch_kernel( queue, &blur_axis<Strided<TFV,1>>, blocks_for( np ), BLOCK, 0, nx, ny, a, r, ( const double * ) ker,
                                   ( const double * ) wsum, src, dst );
                else
                    launch_kernel( queue, &blur_axis<FlatDoubles>, blocks_for( np ), BLOCK, 0, nx, ny, a, r, ( const double * ) ker,
                                   ( const double * ) wsum, FlatDoubles{ s1 }, dst );
            }
            cur = s;
            tables = true;
        }
        if ( tables || ( moments && ! cur_moments ) ) {
            launch_kernel( queue, &image_prefix, blocks_for( ny ), BLOCK, 0, nx, ny, hx, ( const double * ) v, s0, moments ? s1 : nullptr,
                           moments ? s2 : nullptr );
            cur_moments = moments;
        }
        dev = DensImage{ x0, y0, hx, hy, nx, ny, v, s0, moments ? s1 : nullptr, moments ? s2 : nullptr };
    }
};

/// an image of degree 1, 2 or 3 ( `geom[ 2 ]`, 0 read as 1 ): its knots and coefficients gathered as doubles, the prefixes of its rows, once.
/// No continuation ( `possible` is false, as for a mesh: the CPU does not convolve a polynomial image either )
struct Image1DensityHost {
    using Dev = DensImage1;
    Dev     dev{};
    static constexpr bool possible = false;

    template<class In>
    bool prepare( const CudaQueue &queue, auto &allocator, const In &in, const double *geom ) {
        const int deg = geom[ 2 ] >= 2 && geom[ 2 ] <= 3 ? int( geom[ 2 ] ) : 1, Q = deg + 1;
        const SI nx = SI( geom[ 4 ] ), ny = SI( geom[ 5 ] ), nk = nx + ny + 2, nc = Q * Q * nx * ny;
        auto vec = [&]( SI m ) { return static_cast<double *>( take( allocator, SI( sizeof( double ) ) * std::max<SI>( m, 1 ) ) ); };
        double *k = vec( nk ), *c = vec( nc ), *p = vec( 3 * Q * ( nx + 1 ) * ny );
        if ( ! k || ! c || ! p )
            return false;
        using TK = std::remove_const_t<typename std::decay_t<decltype( in.knots )>::TF>;
        using TC = std::remove_const_t<typename std::decay_t<decltype( in.coeffs )>::TF>;
        launch_kernel( queue, &gather_doubles<TK>, blocks_for( nk ), BLOCK, 0, nk, strided( in.knots ), k );
        launch_kernel( queue, &gather_doubles<TC>, blocks_for( nc ), BLOCK, 0, nc, strided( in.coeffs ), c );
        launch_kernel( queue, &image1_prefix, blocks_for( ny ), BLOCK, 0, nx, ny, ( const double * ) k, ( const double * ) c, p, deg );
        dev = DensImage1{ nx, ny, geom[ 0 ], geom[ 1 ], k, k + nx + 1, c, p, deg };
        return true;
    }

    double min_scale( const CudaQueue & ) const { return 0; }
    void   at( const CudaQueue &, double, bool ) {}
};

/// gaussians ( see the header )
struct GaussDensityHost {
    using Dev = DensGauss;
    Dev     dev{};
    static constexpr bool possible = true;
    SI      nb = 0;
    double *cx = nullptr, *cy = nullptr, *sigma = nullptr, *s = nullptr, *w = nullptr;
    double  cur = -1;

    template<class In>
    bool prepare( const CudaQueue &queue, auto &allocator, const In &in, const double * ) {
        nb = SI( in.sigma.shape( 0 ) );
        auto vec = [&]( SI m ) { return static_cast<double *>( take( allocator, SI( sizeof( double ) ) * std::max<SI>( m, 1 ) ) ); };
        cx = vec( nb ); cy = vec( nb ); sigma = vec( nb ); s = vec( nb ); w = vec( nb );
        if ( ! cx || ! cy || ! sigma || ! s || ! w )
            return false;
        using TP = std::remove_const_t<typename std::decay_t<decltype( in.pos )>::TF>;
        using TS = std::remove_const_t<typename std::decay_t<decltype( in.sigma )>::TF>;
        using TM = std::remove_const_t<typename std::decay_t<decltype( in.mass )>::TF>;
        if ( nb > 0 ) {
            launch_kernel( queue, &gather_centres<TP>, blocks_for( nb ), BLOCK, 0, nb, strided( in.pos ), cx, cy );
            launch_kernel( queue, &gather_doubles<TS>, blocks_for( nb ), BLOCK, 0, nb, strided( in.sigma ), sigma );
            launch_kernel( queue, &gather_doubles<TM>, blocks_for( nb ), BLOCK, 0, nb, strided( in.mass ), w );
        }
        return true;
    }

    /// `smallest_sigma / 4` ( one read back of the widths )
    double min_scale( const CudaQueue &queue ) const {
        std::vector<double> h( std::max<SI>( nb, 1 ), 0.0 );
        if ( nb > 0 )
            read_back( queue, h.data(), ( const double * ) sigma, nb );
        double r = h[ 0 ];
        for ( SI i = 1; i < nb; ++i ) r = std::min( r, h[ i ] );
        return r / 4;
    }

    void at( const CudaQueue &queue, double sc, bool ) {
        if ( sc != cur && nb > 0 )
            launch_kernel( queue, &gauss_widths, blocks_for( nb ), BLOCK, 0, nb, ( const double * ) sigma, sc, s );
        cur = sc;
        dev = DensGauss{ nb, cx, cy, s, w };
    }
};

/// a mesh, 2D ( `Density2D.cuh::DensMesh` ) or 3D ( `Density3D.cuh::DensMesh3` ): the call's tensors gathered as doubles and ints.
/// THE CONTINUATION IS THE CPU'S ( `sdotplan/convolved/MeshPath.h` ): `MeshPath` runs on host copies of the nodes, the simplices and
/// the values ( read back once, at the first question ), a stage uploads its values `[ ne + H, D + 1 ]`; with an envelope ( `H > 0` )
/// the cells walk the union of the mesh and of the envelope, built by `MeshUnion` and uploaded once. `s = 0` is the mesh as given.
template<int D>
struct MeshDensityHostT {
    static constexpr int K = D + 1;
    using Dev = std::conditional_t<D == 2, DensMesh, gpu3d::DensMesh3>;
    using Path = sdotplan::MeshPath<D,sdotplan::FlatMatrix<double>,sdotplan::FlatMatrix<int>,sdotplan::FlatMatrix<double>>;
    static constexpr bool possible = true;
    Dev     dev{}, base{};
    SI      nn = 0, ne = 0, nb = 0;
    double *pn = nullptr, *px = nullptr, *py = nullptr, *val = nullptr, *grad = nullptr, *blo = nullptr, *bhi = nullptr;
    int    *tri = nullptr, *links = nullptr;
    double *u_val = nullptr;                             ///< the values of a stage, `[ ne + H, K ]`
    double *u_pn = nullptr, *u_px = nullptr, *u_py = nullptr, *u_grad = nullptr, *u_blo = nullptr, *u_bhi = nullptr;   ///< the union
    int    *u_tri = nullptr, *u_links = nullptr;
    bool    united = false;
    sdotplan::MeshEnvelope<D> env;
    mutable std::vector<double> h_nodes, h_val, h_stage;
    mutable std::vector<int> h_tri;
    mutable sdotplan::FlatMatrix<double> m_nodes, m_val;
    mutable sdotplan::FlatMatrix<int> m_tri;
    mutable std::optional<Path> path;
    double  cur = 0;

    template<class In>
    bool prepare( const CudaQueue &queue, auto &allocator, const In &in, const double * ) {
        nn = SI( in.nodes.shape( 0 ) ); ne = SI( in.tri.shape( 0 ) ); nb = SI( in.lo.shape( 0 ) );
        auto vec = [&]( SI m ) { return static_cast<double *>( take( allocator, SI( sizeof( double ) ) * std::max<SI>( m, 1 ) ) ); };
        auto ivec = [&]( SI m ) { return static_cast<int *>( take( allocator, SI( sizeof( int ) ) * std::max<SI>( m, 1 ) ) ); };
        if constexpr ( D == 2 ) { px = vec( nn ); py = vec( nn ); } else pn = vec( 3 * nn );
        val = vec( K * ne ); grad = vec( K * D * ne ); blo = vec( D * nb ); bhi = vec( D * nb );
        tri = ivec( K * ne ); links = ivec( 4 * nb );
        if ( ! ( D == 2 ? px && py : pn != nullptr ) || ! val || ! grad || ! blo || ! bhi || ! tri || ! links )
            return false;
        using TN = std::remove_const_t<typename std::decay_t<decltype( in.nodes )>::TF>;
        using TV = std::remove_const_t<typename std::decay_t<decltype( in.values )>::TF>;
        using TT = std::remove_const_t<typename std::decay_t<decltype( in.tri )>::TF>;
        using TG = std::remove_const_t<typename std::decay_t<decltype( in.grad )>::TF>;
        using TL = std::remove_const_t<typename std::decay_t<decltype( in.lo )>::TF>;
        using TH = std::remove_const_t<typename std::decay_t<decltype( in.hi )>::TF>;
        using TK = std::remove_const_t<typename std::decay_t<decltype( in.links )>::TF>;
        using TE = std::remove_const_t<typename std::decay_t<decltype( in.env )>::TF>;
        if constexpr ( D == 2 ) launch_kernel( queue, &gather_columns2<TN>, blocks_for( nn ), BLOCK, 0, nn, strided( in.nodes ), px, py );
        else                    launch_kernel( queue, &gather_matrix<TN,double>, blocks_for( 3 * nn ), BLOCK, 0, nn, SI( 3 ), strided( in.nodes ), pn );
        launch_kernel( queue, &gather_matrix<TV,double>, blocks_for( K * ne ), BLOCK, 0, ne, SI( K ), strided( in.values ), val );
        launch_kernel( queue, &gather_matrix<TT,int>, blocks_for( K * ne ), BLOCK, 0, ne, SI( K ), strided( in.tri ), tri );
        launch_kernel( queue, &gather_matrix<TG,double>, blocks_for( K * D * ne ), BLOCK, 0, ne, SI( K * D ), strided( in.grad ), grad );
        launch_kernel( queue, &gather_matrix<TL,double>, blocks_for( D * nb ), BLOCK, 0, nb, SI( D ), strided( in.lo ), blo );
        launch_kernel( queue, &gather_matrix<TH,double>, blocks_for( D * nb ), BLOCK, 0, nb, SI( D ), strided( in.hi ), bhi );
        launch_kernel( queue, &gather_matrix<TK,int>, blocks_for( 4 * nb ), BLOCK, 0, nb, SI( 4 ), strided( in.links ), links );
        if constexpr ( D == 2 ) base = Dev{ ne, nb, px, py, val, tri, grad, blo, bhi, links };
        else                    base = Dev{ ne, nb, pn, val, tri, grad, blo, bhi, links };
        dev = base;

        // the envelope ( small: read back here ), and the buffers of the stages and of the union
        const SI ns = SI( in.env.shape( 0 ) );
        double *e = vec( ns );
        if ( ! e )
            return false;
        launch_kernel( queue, &gather_doubles<TE>, blocks_for( ns ), BLOCK, 0, ns, strided( in.env ), e );
        std::vector<double> h_env( PI( std::max<SI>( ns, 1 ) ) );
        read_back( queue, h_env.data(), ( const double * ) e, ns );
        env = sdotplan::MeshEnvelope<D>( [&]( SI i ) { return h_env[ PI( i ) ]; }, ns );
        const SI NU = nn + env.Nh, EU = ne + env.H, BU = 1 + nb + env.Bh;
        u_val = vec( K * EU );
        if ( ! u_val )
            return false;
        if ( env.H > 0 ) {
            if constexpr ( D == 2 ) { u_px = vec( NU ); u_py = vec( NU ); } else u_pn = vec( 3 * NU );
            u_grad = vec( K * D * EU ); u_blo = vec( D * BU ); u_bhi = vec( D * BU );
            u_tri = ivec( K * EU ); u_links = ivec( 4 * BU );
            if ( ! ( D == 2 ? u_px && u_py : u_pn != nullptr ) || ! u_grad || ! u_blo || ! u_bhi || ! u_tri || ! u_links )
                return false;
        }
        return true;
    }

    /// the host's copies and the path, at the first question
    Path &the_path( const CudaQueue &queue ) const {
        if ( ! path ) {
            h_nodes.resize( PI( D * nn ) );
            if constexpr ( D == 2 ) {
                std::vector<double> x( ( PI( nn ) ) ), y( ( PI( nn ) ) );     // ( the extra parentheses: not a declaration of functions )
                read_back( queue, x.data(), ( const double * ) px, nn );
                read_back( queue, y.data(), ( const double * ) py, nn );
                for ( SI n = 0; n < nn; ++n ) { h_nodes[ PI( 2 * n ) ] = x[ PI( n ) ]; h_nodes[ PI( 2 * n + 1 ) ] = y[ PI( n ) ]; }
            } else
                read_back( queue, h_nodes.data(), ( const double * ) pn, 3 * nn );
            h_val.resize( PI( K * ne ) );
            h_tri.resize( PI( K * ne ) );
            read_back( queue, h_val.data(), ( const double * ) val, K * ne );
            read_back( queue, h_tri.data(), ( const int * ) tri, K * ne );
            m_nodes = { h_nodes.data(), nn, D };
            m_val = { h_val.data(), ne, K };
            m_tri = { h_tri.data(), ne, K };
            path.emplace( m_nodes, m_tri, m_val, env.H, env.fill );
        }
        return *path;
    }

    double min_scale( const CudaQueue &queue ) const { return the_path( queue ).min_scale(); }

    void at( const CudaQueue &queue, double s, bool ) {
        Path &p = the_path( queue );
        if ( ! ( s > 0 ) || ! p.smooths() ) { dev = base; cur = 0; return; }
        if ( s == cur )
            return;
        cur = s;
        p.stage_values( s, h_stage );
        cuda_check( cudaMemcpyAsync( u_val, h_stage.data(), sizeof( double ) * h_stage.size(), cudaMemcpyHostToDevice, queue.stream ), "copy of a mesh stage" );
        cuda_check( cudaStreamSynchronize( queue.stream ), "sync ( mesh stage )" );
        if ( env.H > 0 ) {
            unite( queue );
            if constexpr ( D == 2 ) dev = Dev{ ne + env.H, 1 + nb + env.Bh, u_px, u_py, u_val, u_tri, u_grad, u_blo, u_bhi, u_links };
            else                    dev = Dev{ ne + env.H, 1 + nb + env.Bh, u_pn, u_val, u_tri, u_grad, u_blo, u_bhi, u_links };
        } else {
            dev = base;
            dev.val = u_val;
        }
    }

    /// the union with the envelope ( `sdotplan::MeshUnion` ), on the card: once
    void unite( const CudaQueue &queue ) {
        if ( united )
            return;
        united = true;
        std::vector<double> g( PI( K * D * ne ) ), l( PI( D * nb ) ), h( PI( D * nb ) );
        std::vector<int> k( PI( 4 * nb ) );
        read_back( queue, g.data(), ( const double * ) grad, K * D * ne );
        read_back( queue, l.data(), ( const double * ) blo, D * nb );
        read_back( queue, h.data(), ( const double * ) bhi, D * nb );
        read_back( queue, k.data(), ( const int * ) links, 4 * nb );
        sdotplan::MeshUnion<D> u;
        u.build( nn, ne, nb, [&]( SI n, int c ) { return h_nodes[ PI( n * D + c ) ]; }, [&]( SI e, int i ) { return h_tri[ PI( e * K + i ) ]; },
                 [&]( SI e, int i, int c ) { return g[ PI( ( e * K + i ) * D + c ) ]; }, []( SI, int ) { return 0.0; },
                 [&]( SI n, int c ) { return l[ PI( n * D + c ) ]; }, [&]( SI n, int c ) { return h[ PI( n * D + c ) ]; },
                 [&]( SI n, int j ) { return k[ PI( n * 4 + j ) ]; }, env );
        auto up = [&]( auto *dst, const auto &src, const char *what ) {
            cuda_check( cudaMemcpyAsync( dst, src.data(), sizeof( src[ 0 ] ) * src.size(), cudaMemcpyHostToDevice, queue.stream ), what );
        };
        if constexpr ( D == 2 ) {
            std::vector<double> x( PI( u.N ) ), y( PI( u.N ) );
            for ( SI n = 0; n < u.N; ++n ) { x[ PI( n ) ] = u.nodes[ PI( 2 * n ) ]; y[ PI( n ) ] = u.nodes[ PI( 2 * n + 1 ) ]; }
            up( u_px, x, "copy of the mesh union" ); up( u_py, y, "copy of the mesh union" );
            cuda_check( cudaStreamSynchronize( queue.stream ), "sync ( mesh union )" );
        } else
            up( u_pn, u.nodes, "copy of the mesh union" );
        const std::vector<int> t( u.sx.begin(), u.sx.end() ), q( u.links.begin(), u.links.end() );
        up( u_tri, t, "copy of the mesh union" ); up( u_links, q, "copy of the mesh union" );
        up( u_grad, u.grads, "copy of the mesh union" ); up( u_blo, u.lo, "copy of the mesh union" ); up( u_bhi, u.hi, "copy of the mesh union" );
        cuda_check( cudaStreamSynchronize( queue.stream ), "sync ( mesh union )" );
    }
};

using MeshDensityHost = MeshDensityHostT<2>;
using Mesh3DensityHost = MeshDensityHostT<3>;

/// gaussians in 3D: the same as `GaussDensityHost`, the centres `[ nb, 3 ]` -- and, from `min_for_tree` gaussians on, THE TREE of the
/// CPU ( `GaussianTree.h`, as `sdotplan/convolved/SumOfGaussians.h` builds it ): built here once ( one read back of the gaussians ),
/// copied to the card, walked by each cell ( `Density3D.cuh::gauss3_fill` ). A stage only changes `s2`: the widths of the terms and
/// the groups that merge are computed by the walk.
struct Gauss3DensityHost {
    using Dev = gpu3d::DensGauss3;
    using Tree = GaussianTree<double,3>;
    static constexpr SI min_for_tree = 16;               ///< `Convolved<SumOfGaussians>::min_for_tree`
    Dev     dev{};
    static constexpr bool possible = true;
    SI      nb = 0;
    double *c = nullptr, *sigma = nullptr, *s = nullptr, *w = nullptr;
    double  cur = -1;
    Tree    tree;
    SI      nn = 0;                                      ///< the nodes on the card ( 0: no tree )
    double *nd = nullptr, *it = nullptr;
    int    *nl = nullptr;
    std::vector<double> h_nd, h_it;                      ///< ( the host's copies outlive the asynchronous copies )
    std::vector<int>    h_nl;

    template<class In>
    bool prepare( const CudaQueue &queue, auto &allocator, const In &in, const double * ) {
        nb = SI( in.sigma.shape( 0 ) );
        auto vec = [&]( SI m ) { return static_cast<double *>( take( allocator, SI( sizeof( double ) ) * std::max<SI>( m, 1 ) ) ); };
        c = vec( 3 * nb ); sigma = vec( nb ); s = vec( nb ); w = vec( nb );
        if ( ! c || ! sigma || ! s || ! w )
            return false;
        using TP = std::remove_const_t<typename std::decay_t<decltype( in.pos )>::TF>;
        using TS = std::remove_const_t<typename std::decay_t<decltype( in.sigma )>::TF>;
        using TM = std::remove_const_t<typename std::decay_t<decltype( in.mass )>::TF>;
        if ( nb > 0 ) {
            launch_kernel( queue, &gather_matrix<TP,double>, blocks_for( 3 * nb ), BLOCK, 0, nb, SI( 3 ), strided( in.pos ), c );
            launch_kernel( queue, &gather_doubles<TS>, blocks_for( nb ), BLOCK, 0, nb, strided( in.sigma ), sigma );
            launch_kernel( queue, &gather_doubles<TM>, blocks_for( nb ), BLOCK, 0, nb, strided( in.mass ), w );
        }
        return nb < min_for_tree || prepare_tree( queue, allocator );
    }

    /// the tree, on the host then on the card ( see the class )
    bool prepare_tree( const CudaQueue &queue, auto &allocator ) {
        std::vector<double> hc( 3 * nb ), hs( nb ), hw( nb );
        read_back( queue, hc.data(), ( const double * ) c, 3 * nb );
        read_back( queue, hs.data(), ( const double * ) sigma, nb );
        read_back( queue, hw.data(), ( const double * ) w, nb );
        tree.build( int( nb ), [&]( int i, double *x, double &si, double &wi ) {
            for ( int d = 0; d < 3; ++d ) x[ d ] = hc[ 3 * i + d ];
            si = hs[ i ];
            wi = hw[ i ];
        } );
        // its depth: the walk's stack is one slot per lane ( `gauss3_fill` ), 32 slots for at most the depth plus one entries
        std::vector<int> depth( tree.nodes.size(), 0 );
        int max_depth = 0;
        for ( std::size_t k = 0; k < tree.nodes.size(); ++k ) {
            max_depth = std::max( max_depth, depth[ k ] );
            if ( tree.nodes[ k ].left >= 0 )
                depth[ tree.nodes[ k ].left ] = depth[ tree.nodes[ k ].right ] = depth[ k ] + 1;
        }
        if ( max_depth > 30 )                            // ( more than 4e9 gaussians: every cell sees every gaussian )
            return true;
        const SI m = SI( tree.nodes.size() );
        h_nd.resize( std::size_t( Dev::ND ) * m );
        h_nl.resize( std::size_t( 4 ) * m );
        for ( SI k = 0; k < m; ++k ) {
            const auto &n = tree.nodes[ k ];
            double *o = h_nd.data() + Dev::ND * k;
            for ( int d = 0; d < 3; ++d ) { o[ d ] = n.lo[ d ]; o[ 3 + d ] = n.hi[ d ]; o[ 6 + d ] = n.mu[ d ]; }
            o[ 9 ] = n.mass; o[ 10 ] = n.var; o[ 11 ] = n.s_min; o[ 12 ] = n.s_max; o[ 13 ] = n.radius;
            int *l = h_nl.data() + 4 * k;
            l[ 0 ] = n.begin; l[ 1 ] = n.end; l[ 2 ] = n.left; l[ 3 ] = n.right;
        }
        h_it.resize( std::size_t( 5 ) * nb );
        for ( SI i = 0; i < nb; ++i ) {
            const auto &t = tree.items[ i ];
            double *o = h_it.data() + 5 * i;
            o[ 0 ] = t.c[ 0 ]; o[ 1 ] = t.c[ 1 ]; o[ 2 ] = t.c[ 2 ]; o[ 3 ] = t.s; o[ 4 ] = t.w;
        }
        nd = vec_of<double>( allocator, h_nd.size() );
        nl = vec_of<int>( allocator, h_nl.size() );
        it = vec_of<double>( allocator, h_it.size() );
        if ( ! nd || ! nl || ! it )
            return false;
        cuda_check( cudaMemcpyAsync( nd, h_nd.data(), sizeof( double ) * h_nd.size(), cudaMemcpyHostToDevice, queue.stream ), "copy of the gaussian tree" );
        cuda_check( cudaMemcpyAsync( nl, h_nl.data(), sizeof( int ) * h_nl.size(), cudaMemcpyHostToDevice, queue.stream ), "copy of the gaussian tree" );
        cuda_check( cudaMemcpyAsync( it, h_it.data(), sizeof( double ) * h_it.size(), cudaMemcpyHostToDevice, queue.stream ), "copy of the gaussian tree" );
        nn = m;
        return true;
    }

    template<class T>
    static T *vec_of( auto &allocator, std::size_t m ) { return static_cast<T *>( take( allocator, SI( sizeof( T ) * std::max<std::size_t>( m, 1 ) ) ) ); }

    /// `smallest_sigma / 4` ( one read back of the widths )
    double min_scale( const CudaQueue &queue ) const {
        std::vector<double> h( std::max<SI>( nb, 1 ), 0.0 );
        if ( nb > 0 )
            read_back( queue, h.data(), ( const double * ) sigma, nb );
        double r = h[ 0 ];
        for ( SI i = 1; i < nb; ++i ) r = std::min( r, h[ i ] );
        return r / 4;
    }

    void at( const CudaQueue &queue, double sc, bool ) {
        if ( nn ) {                                      // the walk convolves
            dev = Dev{ nb, c, sigma, w, nn, nd, nl, it, sc * sc, tree.theta, sc > 0 ? tree.eps : tree.eps_exact };
            return;
        }
        if ( sc != cur && nb > 0 )
            launch_kernel( queue, &gauss_widths, blocks_for( nb ), BLOCK, 0, nb, ( const double * ) sigma, sc, s );
        cur = sc;
        dev = Dev{ nb, c, s, w };
    }
};

/// the host class of what the call hands over: a 0-d tensor ( or a number ) is a constant
template<class In> struct DensityHostOf { using type = ConstDensityHost; };
template<class V> struct DensityHostOf<ImageIn<V>> { using type = ImageDensityHost<std::remove_const_t<typename V::TF>>; };
template<class K,class C> struct DensityHostOf<Image1In<K,C>> { using type = Image1DensityHost; };
template<class P,class S,class M> struct DensityHostOf<GaussIn<P,S,M>> { using type = GaussDensityHost; };
template<class P,class S,class M> struct DensityHostOf<Gauss3In<P,S,M>> { using type = Gauss3DensityHost; };
template<class N,class V,class T,class G,class L,class H,class K,class EV> struct DensityHostOf<MeshIn<N,V,T,G,L,H,K,EV>> { using type = MeshDensityHost; };
template<class N,class V,class T,class G,class L,class H,class K,class EV> struct DensityHostOf<Mesh3In<N,V,T,G,L,H,K,EV>> { using type = Mesh3DensityHost; };

} // namespace sdot::gpu2d

#include "DensityHost3D.cuh"                           // ( the 3D images: `DensityHostOf< Image3In >` )
#include "DensityHostCodim2D.cuh"                     // ( a 2D `CodimMesh`: `DensityHostOf< CodimIn >` )
#include "DensityHostCodim3D.cuh"                     // ( a 3D `CodimMesh`: `DensityHostOf< Codim3In >` )
