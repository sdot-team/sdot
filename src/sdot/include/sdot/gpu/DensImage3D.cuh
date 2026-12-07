#pragma once

// =====================================================================================
// AN `Image` AS THE DENSITY OF THE CARD'S 3D CELLS: a value per pixel ( degree 0 ) or a tensor polynomial per pixel in the
// Bernstein basis ( `Image( degree = 1 or 3 )`, `PolynomialPixel.h` ), on a grid of DIAGONAL frame and any knots. Integrated by the
// generic walk of `Density3D.cuh::elem3_cell`: the pixels are its elements ( `BoxElem3` ), found from the cell's box by their
// knots ( `VoxelSource3`: a binary search per axis, nothing stored but the image ), each classified against the cell's planes,
// integrated whole when it is inside ( closed forms ), else by the cones of its clipped faces and sections.
//
// The pixels' values are read where they are ( the call's tensor, any strides, when it holds doubles: `DensityHost3D.cuh` ), so
// the card holds no copy of the image but for the width continuation ( two blurred images ) or a float input ( its doubles ).
// A pixel whose density is zero is skipped before anything is computed.
// =====================================================================================

namespace sdot::gpu3d {

/// an image on a grid of diagonal frame ( global coordinates: `kx[ 0 .. nx ]` the knots of axis x, ... ). `DEG = 0`: the value of
/// pixel `( i, j, k )` is `v[ i s0 + j s1 + k s2 ]`; `DEG = 1` or `3`: its Bernstein coefficient `c = ( a Q + b ) Q + e` ( `Q = DEG + 1`,
/// `a` along x, the slowest ) is `v[ i s0 + j s1 + k s2 + c s3 ]`
template<int DEG>
struct DensImage3 {
    SI            nx = 0, ny = 0, nz = 0;
    const double *kx = nullptr, *ky = nullptr, *kz = nullptr;
    const double *v = nullptr;
    SI            s0 = 0, s1 = 0, s2 = 0, s3 = 0;
};

template<> constexpr bool is_dens3<DensImage3<0>> = true;
template<> constexpr bool is_dens3<DensImage3<1>> = true;
template<> constexpr bool is_dens3<DensImage3<2>> = true;
template<> constexpr bool is_dens3<DensImage3<3>> = true;

/// a trilinear polynomial in the Bernstein basis of a box: `sum c[ 4 a + 2 b + e ] B_a( tx ) B_b( ty ) B_e( tz )`, `t = ( x - x0 ) i`
struct Trilinear3 {
    static constexpr int P = 1;                          ///< ( along each axis )
    static constexpr int degree = 3;                     ///< ( total, in `x` )
    double c[ 8 ];
    double x0, y0, z0, ix, iy, iz;
    __device__ __forceinline__ double operator()( double x, double y, double z ) const {
        const double tx = ( x - x0 ) * ix, ty = ( y - y0 ) * iy, tz = ( z - z0 ) * iz;
        double r[ 4 ];
#pragma unroll
        for ( int q = 0; q < 4; ++q )
            r[ q ] = c[ 2 * q ] + tz * ( c[ 2 * q + 1 ] - c[ 2 * q ] );
        const double s0 = r[ 0 ] + ty * ( r[ 1 ] - r[ 0 ] ), s1 = r[ 2 ] + ty * ( r[ 3 ] - r[ 2 ] );
        return s0 + tx * ( s1 - s0 );
    }
};

/// a tensor polynomial of degree `P_` along each axis in the Bernstein basis of a box ( `PolynomialPixel.h`: C order, x the slowest ):
/// `sum c[ ( a ( P + 1 ) + b ) ( P + 1 ) + e ] B_a( tx ) B_b( ty ) B_e( tz )` -- an `Image( degree = 3 )`'s pixel
template<int P_>
struct TensorPoly3 {
    static constexpr int P = P_, Q = P_ + 1;
    static constexpr int degree = 3 * P_;                ///< ( total, in `x` )
    double c[ Q * Q * Q ];
    double x0, y0, z0, ix, iy, iz;
    __device__ __forceinline__ double operator()( double x, double y, double z ) const {
        double bx[ Q ], by[ Q ], bz[ Q ];
        gpu2d::bern1<P>( ( x - x0 ) * ix, bx );
        gpu2d::bern1<P>( ( y - y0 ) * iy, by );
        gpu2d::bern1<P>( ( z - z0 ) * iz, bz );
        double r = 0;
#pragma unroll
        for ( int a = 0; a < Q; ++a ) {
            double s = 0;
#pragma unroll
            for ( int b = 0; b < Q; ++b ) {
                double t = 0;
#pragma unroll
                for ( int e = 0; e < Q; ++e )
                    t += c[ ( a * Q + b ) * Q + e ] * bz[ e ];
                s += t * by[ b ];
            }
            r += s * bx[ a ];
        }
        return r;
    }
};

/// A PIXEL, in the seed's frame ( see `Density3D.cuh`, the elements ): node `a + 2 b + 4 e` at `( x_a, y_b, z_e )`, face `2 axis + side`
/// ( side 0 the low one ), `in` in pixels ( `MESH3_TOL` on that scale ). `F`: an `Affine3` of zero gradient ( degree 0 ), a `Trilinear3`
/// or a `TensorPoly3`
template<class F_>
struct BoxElem3 {
    static constexpr int NV = 8, NF = 6;
    using F = F_;
    double  N[ 8 ][ 3 ];
    double  lo[ 3 ], h[ 3 ];
    Affine3 in[ 6 ];
    F       f;

    __device__ __forceinline__ void set_box( const double ( &l )[ 3 ], const double ( &u )[ 3 ] ) {
        for ( int a = 0; a < 3; ++a ) { lo[ a ] = l[ a ]; h[ a ] = u[ a ] - l[ a ]; }
        for ( int v = 0; v < 8; ++v )
            for ( int a = 0; a < 3; ++a )
                N[ v ][ a ] = ( v >> a ) & 1 ? u[ a ] : l[ a ];
        for ( int a = 0; a < 3; ++a ) {
            const double ih = 1 / h[ a ];
            in[ 2 * a ]     = Affine3{ 0, a == 0 ? ih : 0, a == 1 ? ih : 0, a == 2 ? ih : 0, l[ 0 ], l[ 1 ], l[ 2 ] };
            in[ 2 * a + 1 ] = Affine3{ 1, a == 0 ? -ih : 0, a == 1 ? -ih : 0, a == 2 ? -ih : 0, l[ 0 ], l[ 1 ], l[ 2 ] };
        }
    }

    /// the apex of the cones of its pieces ( `Density3D.cuh::elem3_item` ): `g` clamped into the pixel, where its polynomial is read
    __device__ __forceinline__ void apex( double ( &g )[ 3 ] ) const {
        for ( int a = 0; a < 3; ++a )
            g[ a ] = fmin( fmax( g[ a ], lo[ a ] ), lo[ a ] + h[ a ] );
    }

    /// whether the pixel holds the box `[ l, u ]` ( the seed's frame ) with a margin `mg`: none of its faces meets the cell
    __device__ __forceinline__ bool holds( const double ( &l )[ 3 ], const double ( &u )[ 3 ], double mg ) const {
        bool r = true;
        for ( int a = 0; a < 3; ++a )
            r = r && lo[ a ] < l[ a ] - mg && lo[ a ] + h[ a ] > u[ a ] + mg;
        return r;
    }

    /// the four corners of face `i`, in turn
    template<class P>
    __device__ __forceinline__ void face( int i, P &r ) const {
        const int a = i >> 1, s = i & 1;
        const int bb = a == 0 ? 1 : 0, ee = a == 2 ? 1 : 2;         // ( the two other axes )
        const int base = s << a;
        const int cyc[ 4 ] = { 0, 1 << bb, ( 1 << bb ) | ( 1 << ee ), 1 << ee };
        for ( int q = 0; q < 4; ++q ) {
            const int v = base | cyc[ q ];
            r.push( N[ v ][ 0 ], N[ v ][ 1 ], N[ v ][ 2 ] );
        }
    }

    /// the nodes on the plane and the crossings of the twelve edges ( at most a hexagon ), turned counterclockwise about `n`
    template<class P>
    __device__ __forceinline__ void section( const double ( &hv )[ 8 ], double tol, double nx, double ny, double nz, P &cap ) const {
        cap.n = 0;
        for ( int v = 0; v < 8; ++v )
            if ( fabs( hv[ v ] ) <= tol )
                cap.push( N[ v ][ 0 ], N[ v ][ 1 ], N[ v ][ 2 ] );
        for ( int a = 0; a < 3; ++a )
            for ( int v = 0; v < 8; ++v ) {
                if ( ( v >> a ) & 1 )
                    continue;
                const int w = v | ( 1 << a );
                if ( ( hv[ v ] > tol && hv[ w ] < -tol ) || ( hv[ v ] < -tol && hv[ w ] > tol ) ) {
                    const double t = hv[ v ] / ( hv[ v ] - hv[ w ] );
                    cap.push( N[ v ][ 0 ] + t * ( N[ w ][ 0 ] - N[ v ][ 0 ] ), N[ v ][ 1 ] + t * ( N[ w ][ 1 ] - N[ v ][ 1 ] ),
                              N[ v ][ 2 ] + t * ( N[ w ][ 2 ] - N[ v ][ 2 ] ) );
                }
            }
        if ( cap.n < 3 ) {
            cap.n = 0;
            return;
        }
        // a convex polygon: its vertices by their angle about the centre, counterclockwise about `n` ( a pseudo-angle, monotone in
        // the angle of `atan2( a, b )` on `( -pi, pi ]`: no transcendental )
        double cx = 0, cy = 0, cz = 0;
        for ( int q = 0; q < cap.n; ++q ) { cx += cap.x[ q ]; cy += cap.y[ q ]; cz += cap.z[ q ]; }
        cx /= cap.n; cy /= cap.n; cz /= cap.n;
        const double ux = cap.x[ 0 ] - cx, uy = cap.y[ 0 ] - cy, uz = cap.z[ 0 ] - cz;
        const double wx = ny * uz - nz * uy, wy = nz * ux - nx * uz, wz = nx * uy - ny * ux;     // n x u
        double ang[ P::CAP ];
        for ( int q = 0; q < cap.n; ++q ) {
            const double dx = cap.x[ q ] - cx, dy = cap.y[ q ] - cy, dz = cap.z[ q ] - cz;
            const double a = dx * wx + dy * wy + dz * wz, b = dx * ux + dy * uy + dz * uz, s = fabs( a ) + fabs( b );
            const double r = s > 0 ? a / s : 0;
            ang[ q ] = b >= 0 ? r : a >= 0 ? 2 - r : -2 - r;
        }
        for ( int q = 1; q < cap.n; ++q )
            for ( int r = q; r > 0 && ang[ r - 1 ] > ang[ r ]; --r ) {
                double t = ang[ r ]; ang[ r ] = ang[ r - 1 ]; ang[ r - 1 ] = t;
                t = cap.x[ r ]; cap.x[ r ] = cap.x[ r - 1 ]; cap.x[ r - 1 ] = t;
                t = cap.y[ r ]; cap.y[ r ] = cap.y[ r - 1 ]; cap.y[ r - 1 ] = t;
                t = cap.z[ r ]; cap.z[ r ] = cap.z[ r - 1 ]; cap.z[ r - 1 ] = t;
            }
    }

    /// strictly inside the cell: the pixel itself, closed forms ( `int_0^1 t^p B_q`: `I0 = 1 / 2`, `I1 = ( 1 / 6, 1 / 3 )`,
    /// `I2 = ( 1 / 12, 1 / 4 )` )
    template<bool MOM>
    __device__ __forceinline__ void whole( DensSums3 &acc ) const {
        const double V = h[ 0 ] * h[ 1 ] * h[ 2 ];
        if constexpr ( is_affine3<F> ) {
            const double m = f.c * V;                     // ( a constant: no gradient )
            acc.m += m;
            if constexpr ( MOM ) {
                const double cx = lo[ 0 ] + h[ 0 ] / 2, cy = lo[ 1 ] + h[ 1 ] / 2, cz = lo[ 2 ] + h[ 2 ] / 2;
                acc.mx += m * cx; acc.my += m * cy; acc.mz += m * cz;
                acc.m2 += m * ( cx * cx + cy * cy + cz * cz + ( h[ 0 ] * h[ 0 ] + h[ 1 ] * h[ 1 ] + h[ 2 ] * h[ 2 ] ) / 12 );
            }
        } else {
            // a tensor polynomial of degree `P` per axis ( `c` in C order, x the slowest ): its mean is the mean of `c`; per axis,
            // `int x B_q = lo I0 + h I1( q )`, `int x^2 B_q = lo^2 I0 + 2 lo h I1( q ) + h^2 I2( q )`, `Im( q ) = int_0^1 t^m B_q`, the other
            // two axes giving `I0^2`
            constexpr int P = F::P, Q = P + 1, NC = Q * Q * Q;
            double s = 0;
            for ( int q = 0; q < NC; ++q ) s += f.c[ q ];
            acc.m += V * s / NC;
            if constexpr ( MOM ) {
                const double I0 = 1.0 / Q;
                double m1[ 3 ] = {}, m2[ 3 ] = {};
                for ( int q = 0; q < NC; ++q ) {
                    const int qa[ 3 ] = { q / ( Q * Q ), ( q / Q ) % Q, q % Q };
                    for ( int a = 0; a < 3; ++a ) {
                        const double i1 = gpu2d::bern_moment( P, qa[ a ], 1 ), i2 = gpu2d::bern_moment( P, qa[ a ], 2 );
                        m1[ a ] += f.c[ q ] * ( lo[ a ] * I0 + h[ a ] * i1 );
                        m2[ a ] += f.c[ q ] * ( lo[ a ] * lo[ a ] * I0 + 2 * lo[ a ] * h[ a ] * i1 + h[ a ] * h[ a ] * i2 );
                    }
                }
                const double I00 = I0 * I0;
                acc.mx += V * m1[ 0 ] * I00; acc.my += V * m1[ 1 ] * I00; acc.mz += V * m1[ 2 ] * I00;
                acc.m2 += V * ( m2[ 0 ] + m2[ 1 ] + m2[ 2 ] ) * I00;
            }
        }
    }
};

/// the knots `k[ 0 .. n ]` of an axis met by `[ a, b ]`: the pixels `[ first, last )`
__device__ __forceinline__ void knot_span( const double *k, SI n, double a, double b, SI &first, SI &last ) {
    SI lo = 0, hi = n;                                   // the last knot `<= a` ( 0 if none )
    while ( hi - lo > 1 ) { const SI m = ( lo + hi ) / 2; if ( k[ m ] <= a ) lo = m; else hi = m; }
    first = lo;
    SI l2 = 0, h2 = n;                                   // the first knot `>= b` ( `n` if none )
    while ( h2 - l2 > 1 ) { const SI m = ( l2 + h2 ) / 2; if ( k[ m ] >= b ) h2 = m; else l2 = m; }
    last = h2;
}

/// the pixels of an image as a source of elements ( `Density3D.cuh::elem3_cell` ): those the box meets, by their knots, the
/// `lane`-th of every 32
template<int DEG>
struct VoxelSource3 {
    using F = std::conditional_t<DEG == 0, Affine3, std::conditional_t<DEG == 1, Trilinear3, TensorPoly3<DEG>>>;
    using Elem = BoxElem3<F>;
    const DensImage3<DEG> &im;

    /// the pixels the box `[ lo, hi ]` meets ( global coordinates ): `total` of them, from `b`, `w1 w2` per slice of axis 0
    struct Span { SI b[ 3 ], w1, w2, total; };
    static constexpr bool COOP = true;                   ///< ( `elem3_cell`: a pixel is often larger than the cell, its work shared )
    __device__ __forceinline__ bool coop() const { return true; }   ///< ( the cut pixels shared by the warp, `elem3_cell` )

    __device__ __forceinline__ bool span( const double ( &lo )[ 3 ], const double ( &hi )[ 3 ], Span &sp ) const {
        SI e[ 3 ];
        const double *k[ 3 ] = { im.kx, im.ky, im.kz };
        const SI n[ 3 ] = { im.nx, im.ny, im.nz };
        for ( int a = 0; a < 3; ++a ) {
            // a little WIDER: a pixel that only touches the region must not be lost to a rounding ( `mesh3_walk` )
            const double mg = 1e-9 * ( hi[ a ] - lo[ a ] ) + 1e-12 * fmax( fabs( lo[ a ] ), fabs( hi[ a ] ) );
            knot_span( k[ a ], n[ a ], lo[ a ] - mg, hi[ a ] + mg, sp.b[ a ], e[ a ] );
            if ( e[ a ] <= sp.b[ a ] )
                return false;
        }
        sp.w1 = e[ 1 ] - sp.b[ 1 ]; sp.w2 = e[ 2 ] - sp.b[ 2 ];
        sp.total = ( e[ 0 ] - sp.b[ 0 ] ) * sp.w1 * sp.w2;
        return true;
    }

    /// the `q`-th pixel of a span
    __device__ __forceinline__ SI at( const Span &sp, SI q ) const {
        const SI i = sp.b[ 0 ] + q / ( sp.w1 * sp.w2 ), r = q % ( sp.w1 * sp.w2 ), j = sp.b[ 1 ] + r / sp.w2, l = sp.b[ 2 ] + r % sp.w2;
        return ( i * im.ny + j ) * im.nz + l;
    }

    template<class B>
    __device__ __forceinline__ void for_each( const double ( &lo )[ 3 ], const double ( &hi )[ 3 ], int lane, B &&body ) const {
        Span sp;
        if ( ! span( lo, hi, sp ) )
            return;
        for ( SI q = lane; q < sp.total; q += 32 )
            body( at( sp, q ) );
    }

    __device__ __forceinline__ bool load( SI e, const double ( &O )[ 3 ], Elem &el ) const {
        const SI l = e % im.nz, r = e / im.nz, j = r % im.ny, i = r / im.ny;
        const double *p = im.v + i * im.s0 + j * im.s1 + l * im.s2;
        if constexpr ( DEG == 0 ) {
            const double v = *p;
            if ( v == 0 )
                return false;
            el.f = Affine3{ v, 0, 0, 0, 0, 0, 0 };
        } else {
            constexpr int NC = ( DEG + 1 ) * ( DEG + 1 ) * ( DEG + 1 );
            bool any = false;
            for ( int q = 0; q < NC; ++q ) { el.f.c[ q ] = p[ q * im.s3 ]; any = any || el.f.c[ q ] != 0; }
            if ( ! any )
                return false;
        }
        const double l3[ 3 ] = { im.kx[ i ] - O[ 0 ], im.ky[ j ] - O[ 1 ], im.kz[ l ] - O[ 2 ] };
        const double u3[ 3 ] = { im.kx[ i + 1 ] - O[ 0 ], im.ky[ j + 1 ] - O[ 1 ], im.kz[ l + 1 ] - O[ 2 ] };
        el.set_box( l3, u3 );
        if constexpr ( DEG > 0 ) {
            el.f.x0 = l3[ 0 ]; el.f.y0 = l3[ 1 ]; el.f.z0 = l3[ 2 ];
            el.f.ix = 1 / el.h[ 0 ]; el.f.iy = 1 / el.h[ 1 ]; el.f.iz = 1 / el.h[ 2 ];
        }
        return true;
    }
};

/// A CELL AGAINST AN IMAGE ( `elem3_cell` on its pixels )
template<bool MOM,bool FAC,int FL,int DEG,class Face,class HasFace>
__device__ __forceinline__ void dens3_cell( const DensImage3<DEG> &im, const double ( &O )[ 3 ], const double ( &g )[ 3 ], const double *pl, int nc,
                                            const double ( &lo )[ 3 ], const double ( &hi )[ 3 ], double L, int lane, DensSums3 &acc, double *fl,
                                            const Face &face, const HasFace &has_face ) {
    elem3_cell<MOM,FAC,FL>( VoxelSource3<DEG>{ im }, O, g, pl, nc, lo, hi, L, lane, acc, fl, face, has_face );
}

} // namespace sdot::gpu3d
