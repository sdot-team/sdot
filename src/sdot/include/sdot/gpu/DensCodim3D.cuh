#pragma once

// =====================================================================================
// A `CodimMesh` ON THE CARD, 3D ( lines or surfaces ): the 3D sibling of `DensCodim2D.cuh`, what `Cell3D.cuh` integrates through
// `dens3_cell` ( `DensityHostCodim3D.cuh` fills it ):
//
//   * `codim = 1`, A STAGE OF THE CONTINUATION: the ENVELOPE's tetrahedra as the elements of `Density3D.cuh::elem3_cell` ( the walk
//     of a tetrahedral `Mesh` ), whose density `norm rho exp( -d^2 / s^2 )` brings its own rule ( `GaussAffine3`: `rho` and `d` affine,
//     the closed forms of `integration/GaussDividedDifferences.h` on the cones and the sections, as `CodimMeshElementDensity` ),
//     plus the constant `back` on the whole cell ( the blend: the cones of the cell's faces, `face( j, P )` );
//   * `codim = 2`, THE MEASURE ON M: each element of M ( a segment or a triangle ) clipped by the planes of the cell -- the mass and the
//     moments of `rho` on it, and on each plane the mass a unit move of it sweeps ( `CodimMeasureDensity::facet_part`: `sum rho / | u . n |`
//     at the crossings of a segment, `int rho / | n x nu |` along the section of a triangle, decided on the nodes ).
//
// The envelope's elements whose distance is over `8 s` are skipped ( `CodimMesh::negligible` ).
// =====================================================================================

namespace sdot::gpu3d {

/// a `CodimMesh` in 3D: its envelope ( the tetrahedra of `DensMesh3`, `dist` the distance to M at their corners ), the stage, M
struct DensCodim3 {
    DensMesh3     env;
    const double *dist = nullptr;                        ///< `dist[ 4 e + i ]`
    int           codim = 2;                             ///< 1 a stage, 2 the measure ( see the header )
    double        inv_s = 0, norm = 1, back = 0;
    int           K = 2;                                 ///< the nodes of an element of M: 2 ( lines ) or 3 ( surfaces )
    SI            mnb = 0;
    const double *mpn = nullptr, *mrho = nullptr;        ///< `mpn[ 3 q + c ]` its nodes, `rho` at them
    const int    *mel = nullptr;                         ///< `mel[ K e + i ]`
    const double *mblo = nullptr, *mbhi = nullptr;       ///< its hierarchy, `[ mnb, 3 ]`
    const int    *mlinks = nullptr;
};

template<> constexpr bool is_dens3<DensCodim3> = true;

/// `norm rho exp( -u^2 )` on an element of the envelope, `rho` and `u = d / s` affine ( the seed's frame )
struct GaussAffine3 {
    static constexpr bool own_rule = true;
    Affine3 rho, u;

    /// `sum_q f_q G( 0, u_0 .. u_n, extra )` ( `DensCodim2D.cuh::codim_g` )
    __device__ __forceinline__ static double g( int n, const double *uu, int k, const int *idx ) { return gpu2d::codim_g( n, uu, k, idx ); }

    /// the tetrahedron of signed volume `V`: its share of the mass and the moments ( `CodimMeshElementDensity::integrate_moments_over_simplex` )
    template<bool MOM>
    __device__ __forceinline__ void tet( const double ( &X )[ 4 ], const double ( &Y )[ 4 ], const double ( &Z )[ 4 ], double V, DensSums3 &acc ) const {
        double uu[ 4 ], f[ 4 ];
        for ( int q = 0; q < 4; ++q ) { uu[ q ] = u( X[ q ], Y[ q ], Z[ q ] ); f[ q ] = rho( X[ q ], Y[ q ], Z[ q ] ); }
        const double ad = 6 * V;                         // ( signed: `|det|` times the orientation )
        if ( ! ( ad != 0 ) )
            return;
        for ( int q = 0; q < 4; ++q ) {
            const int e1[ 1 ] = { q };
            acc.m += ad * f[ q ] * g( 3, uu, 1, e1 );
            if constexpr ( MOM ) {
                for ( int r = 0; r < 4; ++r ) {
                    const int e2[ 2 ] = { q, r };
                    const double g2 = ad * f[ q ] * ( q == r ? 2.0 : 1.0 ) * g( 3, uu, 2, e2 );
                    acc.mx += g2 * X[ r ]; acc.my += g2 * Y[ r ]; acc.mz += g2 * Z[ r ];
                    for ( int t = 0; t < 4; ++t ) {
                        const int e3[ 3 ] = { q, r, t };
                        const int same = ( q == r ) + ( r == t ) + ( q == t );
                        acc.m2 += ad * f[ q ] * ( X[ r ] * X[ t ] + Y[ r ] * Y[ t ] + Z[ r ] * Z[ t ] ) * ( same == 3 ? 6.0 : same == 1 ? 2.0 : 1.0 ) * g( 3, uu, 3, e3 );
                    }
                }
            }
        }
    }

    /// its mean on the triangle `( a, b, c )`: `2 sum_q f_q G( 0, u, u_q )` ( the integral is `|det| = 2 A` times it )
    __device__ __forceinline__ double mean_tri( const double ( &a )[ 3 ], const double ( &b )[ 3 ], const double ( &c )[ 3 ] ) const {
        const double uu[ 3 ] = { u( a[ 0 ], a[ 1 ], a[ 2 ] ), u( b[ 0 ], b[ 1 ], b[ 2 ] ), u( c[ 0 ], c[ 1 ], c[ 2 ] ) };
        const double f[ 3 ] = { rho( a[ 0 ], a[ 1 ], a[ 2 ] ), rho( b[ 0 ], b[ 1 ], b[ 2 ] ), rho( c[ 0 ], c[ 1 ], c[ 2 ] ) };
        double s = 0;
        for ( int q = 0; q < 3; ++q ) {
            const int e1[ 1 ] = { q };
            s += f[ q ] * g( 2, uu, 1, e1 );
        }
        return 2 * s;
    }
};

/// the envelope's tetrahedra as a source of elements ( `TetSource3`, the density `GaussAffine3` )
struct CodimTetSource3 {
    static constexpr bool COOP = false;
    struct Span {};
    using Elem = TetElemT<GaussAffine3>;
    const DensCodim3 &d;

    template<class B>
    __device__ __forceinline__ void for_each( const double ( &lo )[ 3 ], const double ( &hi )[ 3 ], int lane, B &&body ) const {
        int count = 0;
        mesh3_gather( d.env, lo, hi, [&]( SI ) { return ( count++ & 31 ) == lane; }, body );
    }

    __device__ __forceinline__ bool load( SI e, const double ( &O )[ 3 ], Elem &el ) const {
        const double dmin = fmin( fmin( d.dist[ 4 * e ], d.dist[ 4 * e + 1 ] ), fmin( d.dist[ 4 * e + 2 ], d.dist[ 4 * e + 3 ] ) );
        if ( dmin * d.inv_s > 8 )
            return false;                                // ( under `exp( -64 )` )
        const DensMesh3 &m = d.env;
        const int *q = m.tet + 4 * e;
        for ( int i = 0; i < 4; ++i )
            for ( int c = 0; c < 3; ++c )
                el.N[ i ][ c ] = m.pn[ 3 * q[ i ] + c ] - O[ c ];
        for ( int i = 0; i < 4; ++i )
            el.in[ i ] = Affine3{ i == 0 ? 1.0 : 0.0, m.grad[ 12 * e + 3 * i ], m.grad[ 12 * e + 3 * i + 1 ], m.grad[ 12 * e + 3 * i + 2 ], el.N[ 0 ][ 0 ], el.N[ 0 ][ 1 ], el.N[ 0 ][ 2 ] };
        el.f.rho = Affine3{ d.norm * m.val[ 4 * e ], 0, 0, 0, el.N[ 0 ][ 0 ], el.N[ 0 ][ 1 ], el.N[ 0 ][ 2 ] };
        el.f.u = Affine3{ d.inv_s * d.dist[ 4 * e ], 0, 0, 0, el.N[ 0 ][ 0 ], el.N[ 0 ][ 1 ], el.N[ 0 ][ 2 ] };
        for ( int i = 0; i < 4; ++i ) {
            const double r = d.norm * m.val[ 4 * e + i ], s = d.inv_s * d.dist[ 4 * e + i ];
            el.f.rho.gx += r * el.in[ i ].gx; el.f.rho.gy += r * el.in[ i ].gy; el.f.rho.gz += r * el.in[ i ].gz;
            el.f.u.gx += s * el.in[ i ].gx; el.f.u.gy += s * el.in[ i ].gy; el.f.u.gz += s * el.in[ i ].gz;
        }
        return true;
    }
};

/// the walk of M's hierarchy with the box `[ lo, hi ]` ( global ), the `lane`-th of every 32 elements met
template<class F>
__device__ __forceinline__ void codim3_walk( const DensCodim3 &d, const double ( &lo )[ 3 ], const double ( &hi )[ 3 ], int lane, F &&body ) {
    if ( d.mnb == 0 )
        return;
    double l[ 3 ], h[ 3 ];
    for ( int c = 0; c < 3; ++c ) {
        const double mg = 1e-9 * ( hi[ c ] - lo[ c ] ) + 1e-12 * fmax( fabs( lo[ c ] ), fabs( hi[ c ] ) );
        l[ c ] = lo[ c ] - mg; h[ c ] = hi[ c ] + mg;
    }
    SI stack[ 64 ];
    int top = 0, count = 0;
    stack[ top++ ] = 0;
    while ( top ) {
        const SI n = stack[ --top ];
        if ( d.mbhi[ 3 * n ] < l[ 0 ] || d.mblo[ 3 * n ] > h[ 0 ] || d.mbhi[ 3 * n + 1 ] < l[ 1 ] || d.mblo[ 3 * n + 1 ] > h[ 1 ] ||
             d.mbhi[ 3 * n + 2 ] < l[ 2 ] || d.mblo[ 3 * n + 2 ] > h[ 2 ] )
            continue;
        const int left = d.mlinks[ 4 * n ];
        if ( left >= 0 ) {
            if ( top + 2 <= 64 ) { stack[ top++ ] = d.mlinks[ 4 * n + 1 ]; stack[ top++ ] = left; }
            continue;
        }
        for ( SI e = d.mlinks[ 4 * n + 2 ]; e < d.mlinks[ 4 * n + 3 ]; ++e )
            if ( ( count++ & 31 ) == lane )
                body( e );
    }
}

/// THE MEASURE ON M in the cell ( see the header ): the planes `pl` ( seed's frame, outward: `n . x <= off` inside ), those with a face
template<bool MOM,bool FAC,int FL,class HasFace>
__device__ __forceinline__ void codim3_measure( const DensCodim3 &d, const double ( &O )[ 3 ], const double *pl, int nc, const double ( &lo )[ 3 ],
                                                const double ( &hi )[ 3 ], double L, int lane, DensSums3 &acc, double *fl, const HasFace &has_face ) {
    double glo[ 3 ], ghi[ 3 ];
    for ( int c = 0; c < 3; ++c ) { glo[ c ] = O[ c ] + lo[ c ]; ghi[ c ] = O[ c ] + hi[ c ]; }
    const double tol = 1e-12 * L;
    auto plane = [&]( int j ) { return Affine3{ pl[ 4 * j + 3 ], -pl[ 4 * j ], -pl[ 4 * j + 1 ], -pl[ 4 * j + 2 ], 0, 0, 0 }; };   // ( >= 0 inside )
    auto tol_of = [&]( int j ) { return tol * ( fabs( pl[ 4 * j ] ) + fabs( pl[ 4 * j + 1 ] ) + fabs( pl[ 4 * j + 2 ] ) ); };
    // the segment `[ A, B ]` clipped by the planes but `skip`: `[ t0, t1 ]`
    auto clip_seg = [&]( const double *A, const double *B, int skip, double &t0, double &t1 ) {
        t0 = 0; t1 = 1;
        for ( int j = 0; j < nc && t0 < t1; ++j ) {
            if ( j == skip || ! has_face( j ) )
                continue;
            const Affine3 hp = plane( j );
            const double sa = hp( A[ 0 ], A[ 1 ], A[ 2 ] ), sb = hp( B[ 0 ], B[ 1 ], B[ 2 ] ), tj = tol_of( j );
            if ( sa < -tj && sb < -tj ) { t1 = t0; break; }
            if ( sa < -tj )      t0 = fmax( t0, sa / ( sa - sb ) );
            else if ( sb < -tj ) t1 = fmin( t1, sa / ( sa - sb ) );
        }
    };
    codim3_walk( d, glo, ghi, lane, [&]( SI e ) {
        double X[ 3 ][ 3 ], R[ 3 ];
        for ( int i = 0; i < d.K; ++i ) {
            const int q = d.mel[ d.K * e + i ];
            for ( int c = 0; c < 3; ++c ) X[ i ][ c ] = d.mpn[ 3 * q + c ] - O[ c ];
            R[ i ] = d.mrho[ q ];
        }
        if ( d.K == 2 ) {
            // A SEGMENT: clipped, two Gauss points for the moments
            double t0, t1;
            clip_seg( X[ 0 ], X[ 1 ], -1, t0, t1 );
            if ( t1 > t0 ) {
                double D[ 3 ], len = 0;
                for ( int c = 0; c < 3; ++c ) { D[ c ] = X[ 1 ][ c ] - X[ 0 ][ c ]; len += D[ c ] * D[ c ]; }
                len = sqrt( len );
                const double w = len * ( t1 - t0 ), r0 = R[ 0 ] + t0 * ( R[ 1 ] - R[ 0 ] ), r1 = R[ 0 ] + t1 * ( R[ 1 ] - R[ 0 ] );
                acc.m += w * 0.5 * ( r0 + r1 );
                if constexpr ( MOM ) {
                    const double gq[ 2 ] = { 0.21132486540518711775, 0.78867513459481288225 };
                    for ( int q = 0; q < 2; ++q ) {
                        const double tau = t0 + ( t1 - t0 ) * gq[ q ], r = R[ 0 ] + tau * ( R[ 1 ] - R[ 0 ] );
                        const double x = X[ 0 ][ 0 ] + tau * D[ 0 ], y = X[ 0 ][ 1 ] + tau * D[ 1 ], z = X[ 0 ][ 2 ] + tau * D[ 2 ];
                        acc.mx += 0.5 * w * r * x; acc.my += 0.5 * w * r * y; acc.mz += 0.5 * w * r * z;
                        acc.m2 += 0.5 * w * r * ( x * x + y * y + z * z );
                    }
                }
            }
            if constexpr ( FAC ) {
                // the crossings: `rho / | u . n |`, decided on the nodes
                for ( int j = 0; j < nc && j < FL; ++j ) {
                    if ( ! has_face( j ) )
                        continue;
                    const double nx = pl[ 4 * j ], ny = pl[ 4 * j + 1 ], nz = pl[ 4 * j + 2 ], off = pl[ 4 * j + 3 ];
                    const double nn = sqrt( nx * nx + ny * ny + nz * nz );
                    double s[ 2 ], scale = fabs( off );
                    for ( int i = 0; i < 2; ++i ) {
                        const double dot = nx * X[ i ][ 0 ] + ny * X[ i ][ 1 ] + nz * X[ i ][ 2 ];
                        s[ i ] = dot - off;
                        scale = fmax( scale, fabs( dot ) );
                    }
                    const double tl = 1e-11 * scale;
                    const bool out0 = s[ 0 ] > tl, out1 = s[ 1 ] > tl;
                    if ( out0 == out1 )
                        continue;
                    const int o = out0 ? 0 : 1, in = 1 - o;
                    const double t = s[ in ] > -tl ? 1.0 : s[ o ] / ( s[ o ] - s[ in ] );
                    double P[ 3 ];
                    for ( int c = 0; c < 3; ++c ) P[ c ] = X[ o ][ c ] + t * ( X[ in ][ c ] - X[ o ][ c ] );
                    double a0, a1;
                    clip_seg( P, P, j, a0, a1 );
                    if ( ! ( a1 > a0 ) )
                        continue;
                    double D[ 3 ], len = 0, un = 0;
                    for ( int c = 0; c < 3; ++c ) { D[ c ] = X[ 1 ][ c ] - X[ 0 ][ c ]; len += D[ c ] * D[ c ]; }
                    un = fabs( D[ 0 ] * nx + D[ 1 ] * ny + D[ 2 ] * nz ) / ( sqrt( len ) * nn );
                    if ( un > 0 )
                        fl[ j ] += ( R[ o ] + t * ( R[ in ] - R[ o ] ) ) / un;
                }
            }
            return;
        }
        // A TRIANGLE: `rho` affine on its plane, the polygon clipped by the planes, its fan in closed form
        double E1[ 3 ], E2[ 3 ], nu[ 3 ];
        for ( int c = 0; c < 3; ++c ) { E1[ c ] = X[ 1 ][ c ] - X[ 0 ][ c ]; E2[ c ] = X[ 2 ][ c ] - X[ 0 ][ c ]; }
        nu[ 0 ] = E1[ 1 ] * E2[ 2 ] - E1[ 2 ] * E2[ 1 ]; nu[ 1 ] = E1[ 2 ] * E2[ 0 ] - E1[ 0 ] * E2[ 2 ]; nu[ 2 ] = E1[ 0 ] * E2[ 1 ] - E1[ 1 ] * E2[ 0 ];
        const double J2 = nu[ 0 ] * nu[ 0 ] + nu[ 1 ] * nu[ 1 ] + nu[ 2 ] * nu[ 2 ];
        if ( ! ( J2 > 0 ) )
            return;
        // `rho( x ) = R0 + a ( E2 x nu ) . ( x - X0 ) / J2 + b ( nu x E1 ) . ( x - X0 ) / J2` ( the barycentric coordinates )
        double G1[ 3 ], G2[ 3 ];
        G1[ 0 ] = ( E2[ 1 ] * nu[ 2 ] - E2[ 2 ] * nu[ 1 ] ) / J2; G1[ 1 ] = ( E2[ 2 ] * nu[ 0 ] - E2[ 0 ] * nu[ 2 ] ) / J2; G1[ 2 ] = ( E2[ 0 ] * nu[ 1 ] - E2[ 1 ] * nu[ 0 ] ) / J2;
        G2[ 0 ] = ( nu[ 1 ] * E1[ 2 ] - nu[ 2 ] * E1[ 1 ] ) / J2; G2[ 1 ] = ( nu[ 2 ] * E1[ 0 ] - nu[ 0 ] * E1[ 2 ] ) / J2; G2[ 2 ] = ( nu[ 0 ] * E1[ 1 ] - nu[ 1 ] * E1[ 0 ] ) / J2;
        const Affine3 rho{ R[ 0 ], ( R[ 1 ] - R[ 0 ] ) * G1[ 0 ] + ( R[ 2 ] - R[ 0 ] ) * G2[ 0 ], ( R[ 1 ] - R[ 0 ] ) * G1[ 1 ] + ( R[ 2 ] - R[ 0 ] ) * G2[ 1 ],
                           ( R[ 1 ] - R[ 0 ] ) * G1[ 2 ] + ( R[ 2 ] - R[ 0 ] ) * G2[ 2 ], X[ 0 ][ 0 ], X[ 0 ][ 1 ], X[ 0 ][ 2 ] };
        Poly3<32> p;
        for ( int i = 0; i < 3; ++i ) p.push( X[ i ][ 0 ], X[ i ][ 1 ], X[ i ][ 2 ] );
        for ( int j = 0; j < nc && p.n >= 3; ++j )
            if ( has_face( j ) )
                clip3( p, plane( j ), tol_of( j ) );     // ( lying on a plane: kept, the cells on both sides count it -- measure zero )
        for ( int k = 1; k + 1 < p.n; ++k ) {
            const double x[ 3 ] = { p.x[ 0 ], p.x[ k ], p.x[ k + 1 ] }, y[ 3 ] = { p.y[ 0 ], p.y[ k ], p.y[ k + 1 ] }, z[ 3 ] = { p.z[ 0 ], p.z[ k ], p.z[ k + 1 ] };
            const double ax = x[ 1 ] - x[ 0 ], ay = y[ 1 ] - y[ 0 ], az = z[ 1 ] - z[ 0 ], bx = x[ 2 ] - x[ 0 ], by = y[ 2 ] - y[ 0 ], bz = z[ 2 ] - z[ 0 ];
            const double cx = ay * bz - az * by, cy = az * bx - ax * bz, cz = ax * by - ay * bx;
            const double A = 0.5 * sqrt( cx * cx + cy * cy + cz * cz );
            double f[ 3 ];
            for ( int a = 0; a < 3; ++a ) f[ a ] = rho( x[ a ], y[ a ], z[ a ] );
            const double sf = f[ 0 ] + f[ 1 ] + f[ 2 ];
            acc.m += A * sf / 3;
            if constexpr ( MOM ) {
                for ( int a = 0; a < 3; ++a ) {
                    acc.mx += A / 12 * x[ a ] * ( sf + f[ a ] );
                    acc.my += A / 12 * y[ a ] * ( sf + f[ a ] );
                    acc.mz += A / 12 * z[ a ] * ( sf + f[ a ] );
                }
                double s2 = 0;
                for ( int a = 0; a < 3; ++a )
                    for ( int b = 0; b < 3; ++b ) {
                        const double ab = x[ a ] * x[ b ] + y[ a ] * y[ b ] + z[ a ] * z[ b ];
                        for ( int c = 0; c < 3; ++c ) {
                            const int same = ( a == b ) + ( b == c ) + ( a == c );
                            s2 += ab * f[ c ] * ( same == 3 ? 6.0 : same == 1 ? 2.0 : 1.0 );
                        }
                    }
                acc.m2 += A / 60 * s2;
            }
        }
        if constexpr ( FAC ) {
            // the section of the triangle by plane `j`, clipped by the others: `len ( ra + rb ) / 2 / | sin |`
            for ( int j = 0; j < nc && j < FL; ++j ) {
                if ( ! has_face( j ) )
                    continue;
                const double nx = pl[ 4 * j ], ny = pl[ 4 * j + 1 ], nz = pl[ 4 * j + 2 ], off = pl[ 4 * j + 3 ];
                const double nn = sqrt( nx * nx + ny * ny + nz * nz );
                double s[ 3 ], scale = fabs( off );
                for ( int i = 0; i < 3; ++i ) {
                    const double dot = nx * X[ i ][ 0 ] + ny * X[ i ][ 1 ] + nz * X[ i ][ 2 ];
                    s[ i ] = dot - off;
                    scale = fmax( scale, fabs( dot ) );
                }
                const double tl = 1e-11 * scale;
                int outs[ 3 ], ins[ 3 ], no = 0, ni = 0;
                for ( int i = 0; i < 3; ++i ) { if ( s[ i ] > tl ) outs[ no++ ] = i; else ins[ ni++ ] = i; }
                if ( no == 0 || ni == 0 )
                    continue;
                auto crossing = [&]( int o, int in, double *P, double &r ) {
                    const double t = s[ in ] > -tl ? 1.0 : s[ o ] / ( s[ o ] - s[ in ] );
                    for ( int c = 0; c < 3; ++c ) P[ c ] = X[ o ][ c ] + t * ( X[ in ][ c ] - X[ o ][ c ] );
                    r = R[ o ] + t * ( R[ in ] - R[ o ] );
                };
                double P0[ 3 ], P1[ 3 ], r0, r1;
                if ( no == 1 ) { crossing( outs[ 0 ], ins[ 0 ], P0, r0 ); crossing( outs[ 0 ], ins[ 1 ], P1, r1 ); }
                else           { crossing( outs[ 0 ], ins[ 0 ], P0, r0 ); crossing( outs[ 1 ], ins[ 0 ], P1, r1 ); }
                double a0, a1;
                clip_seg( P0, P1, j, a0, a1 );
                if ( ! ( a1 > a0 ) )
                    continue;
                double len = 0;
                for ( int c = 0; c < 3; ++c ) len += ( P1[ c ] - P0[ c ] ) * ( P1[ c ] - P0[ c ] );
                len = sqrt( len ) * ( a1 - a0 );
                const double cs = ( nu[ 0 ] * nx + nu[ 1 ] * ny + nu[ 2 ] * nz ) / ( sqrt( J2 ) * nn ), sn = sqrt( fmax( 1 - cs * cs, 0.0 ) );
                if ( ! ( sn > 0 ) )
                    continue;
                const double ra = r0 + a0 * ( r1 - r0 ), rb = r0 + a1 * ( r1 - r0 );
                fl[ j ] += len * ( ra + rb ) / 2 / sn;
            }
        }
    } );
}

/// A CELL AGAINST A `CodimMesh` ( see the header )
template<bool MOM,bool FAC,int FL,class Face,class HasFace>
__device__ __forceinline__ void dens3_cell( const DensCodim3 &d, const double ( &O )[ 3 ], const double ( &g )[ 3 ], const double *pl, int nc,
                                            const double ( &lo )[ 3 ], const double ( &hi )[ 3 ], double L, int lane, DensSums3 &acc, double *fl,
                                            const Face &face, const HasFace &has_face ) {
    if ( d.codim == 2 ) {
        codim3_measure<MOM,FAC,FL>( d, O, pl, nc, lo, hi, L, lane, acc, fl, has_face );
        return;
    }
    elem3_cell<MOM,FAC,FL>( CodimTetSource3{ d }, O, g, pl, nc, lo, hi, L, lane, acc, fl, face, has_face );
    if ( d.back != 0 ) {
        // the blend's background on the whole cell: the cones of its faces from `g`, and `back` times their areas ( the faces shared
        // by the lanes )
        const Affine3 b{ d.back, 0, 0, 0, 0, 0, 0 };
        for ( int j = lane; j < nc; j += 32 ) {
            if ( ! has_face( j ) )
                continue;
            Poly3<32> P;
            if ( ! face( j, P ) || P.n < 3 )
                continue;
            cones3<MOM>( P, g[ 0 ], g[ 1 ], g[ 2 ], b, acc );
            if constexpr ( FAC )
                if ( j < FL )
                    fl[ j ] += surface3( P, b, pl[ 4 * j ], pl[ 4 * j + 1 ], pl[ 4 * j + 2 ] );
        }
    }
}

} // namespace sdot::gpu3d
