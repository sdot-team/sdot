#pragma once

// THE SOLVER OF THE DIRACS OF A 3D GRID ( `SumOfDiracsOnAGrid`, `SdotPlanNd._build_grid3` ), A SKELETON: damped Newton on the weights of
// Na x Nb x Nc seeds at the centres of the cubic cells of a grid, the domain being the box of the grid, the density UNIFORM. Index units as
// `GridNewton2D.h`: seed ( a, b, c ) at ( a, b, c ), flat index ( a Nb + b ) Nc + c, the box [ -1/2, h_d - 1/2 ] per axis, psi = w / h^2.
//
//   geometry   the ring-1 cell by its 8 octant pieces ( `Octant3.h`: closed forms, no branch ), by clipping ( `Cell3` ) when a plane of mixed
//              signs cuts it. THE CERTIFICATE ( global for now ): the ring-k cells contain the true ones, so the sum of their volumes exceeds
//              the box exactly when one is wrong; then every cell again one ring further, by clipping ( a skeleton: zones come next )
//   linear     the laplacian of the facets ( `sdotplan/Laplacian.h`, c_ij = area / ( 2 |e| ) ), the multigrid of `sdotplan/Linear.h`
//   start      coarse to fine as in 2D: level l has ceil( N_d / 2^l ) cells of side 2^l h over the same box, psi refined by separable
//              cubic Lagrange interpolation ( psi_f = 4 psi_c )
//   damping    the step halved until no cell falls under half the smallest of the targets and of the start, and the residual decreases
//   outputs    the moments of the cells by clipping, once at the end

#include "GridNewton2D.h"
#include "Octant3.h"
#include "GridLinear3D.h"
#include "GridDist3.h"
#include "../sdotplan/Laplacian.h"
#include "../sdotplan/Linear.h"
#include <memory>
#include <mutex>
#include <unordered_map>
#include <numeric>
#include <string>

namespace sdot {
namespace grid {

/// the sizes of a 3D level: cell counts, and the real box in index units of the level
struct Dims3 {
    int n[ 3 ] = { 0, 0, 0 };
    double h[ 3 ] = { 0, 0, 0 };
    SI size() const { return SI( n[ 0 ] ) * n[ 1 ] * n[ 2 ]; }
    double volume() const { return h[ 0 ] * h[ 1 ] * h[ 2 ]; }
    SI idx( int a, int b, int c ) const { return ( SI( a ) * n[ 1 ] + b ) * n[ 2 ] + c; }
    static Dims3 level( const int *N, int l ) {
        Dims3 g;
        for( int d = 0; d < 3; ++d ) { g.n[ d ] = ( N[ d ] + ( 1 << l ) - 1 ) >> l; g.h[ d ] = std::ldexp( double( N[ d ] ), -l ); }
        return g;
    }
};

/// the moments of a clipped cell ( relative to its seed ): volume, first moments, int |x|^2, by tetrahedra from the seed on the faces
inline void cell3_moments( const sdotplan::Cell3 &cl, double &vol, double *mx, double &m2 ) {
    vol = 0; mx[ 0 ] = mx[ 1 ] = mx[ 2 ] = 0; m2 = 0;
    double ref[ 64 ][ 3 ];
    bool has[ 64 ] = {};
    for( int v = 0; v < cl.nv; ++v ) for( int r = 0; r < 3; ++r ) {
        const int a = cl.t[ v ][ r ], c = cl.t[ v ][ r == 0 ? 2 : r - 1 ], w = cl.tab[ a ][ c ];   // ( on the face `a`: v then w )
        if( ! has[ a ] ) { has[ a ] = true; ref[ a ][ 0 ] = cl.x[ v ]; ref[ a ][ 1 ] = cl.y[ v ]; ref[ a ][ 2 ] = cl.z[ v ]; continue; }
        const double p[ 3 ] = { ref[ a ][ 0 ], ref[ a ][ 1 ], ref[ a ][ 2 ] }, q[ 3 ] = { cl.x[ v ], cl.y[ v ], cl.z[ v ] }, s[ 3 ] = { cl.x[ w ], cl.y[ w ], cl.z[ w ] };
        const double V = ( p[ 0 ] * ( q[ 1 ] * s[ 2 ] - q[ 2 ] * s[ 1 ] ) - p[ 1 ] * ( q[ 0 ] * s[ 2 ] - q[ 2 ] * s[ 0 ] ) + p[ 2 ] * ( q[ 0 ] * s[ 1 ] - q[ 1 ] * s[ 0 ] ) ) / 6;
        vol += V;
        double sum2 = 0, ss = 0;
        for( int d = 0; d < 3; ++d ) {
            const double t = p[ d ] + q[ d ] + s[ d ];
            mx[ d ] += V * t / 4;
            sum2 += p[ d ] * p[ d ] + q[ d ] * q[ d ] + s[ d ] * s[ d ];
            ss += t * t;
        }
        m2 += V * ( sum2 + ss ) / 20;
    }
}

/// the uniform density: the masses are the volumes, H comes from the octant pieces
struct Unit3 {};

/// THE CELLS OF A LEVEL for a given psi: volumes, H, the certificate; with a density other than `Unit3` ( `DistCells3` ), the masses and H
/// from sdot's cells built from the neighbours of the ring that passed
template<class Integ = Unit3>
struct Eval3 {
    static constexpr bool unit = std::is_same_v<Integ,Unit3>;
    std::vector<Integ> integ;                            ///< one per thread
    std::vector<double> mass;                            ///< per cell, index units ( `vol` for the uniform density )
    bool keep_rows = std::getenv( "SDOT_GRID3_ROWS" ) != nullptr;   ///< ( TEMPORARY ) the faces of each row as its own cell sees them
    std::vector<sdotplan::Facet> rowfac;
    bool integ_failed = false;
    Dims3 g;
    Par par;
    std::vector<double> vol;                             ///< per cell, index units
    Op3 op;                                              ///< H, written by the geometry ( `GridLinear3D.h` )
    int ring = 1;                                        ///< the ring that passed the certificate
    int max_ring = 4;
    SI nb_clip = 0;                                      ///< ( the last call ) cells by clipping
    double excess = 0;                                   ///< ( the last call ) sum of the volumes - the box
    // ( cumulated over the calls: evaluations, cells by the octants, by clipping at ring 1, at rings > 1, the evaluations whose ring 1 failed the
    // certificate, the time of the geometry )
    SI c_evals = 0, c_formula = 0, c_clip1 = 0, c_ring = 0, c_failed1 = 0;
    double c_ms = 0;

    Eval3( const Dims3 &g, const Par &par, const Integ &ig = Integ() ) : integ( std::max( par.nt, 1 ), ig ), g( g ), par( par ) { op.par = par; }

    void walls( int a, int b, int c, double *wlo, double *whi ) const {
        const int p[ 3 ] = { a, b, c };
        for( int d = 0; d < 3; ++d ) { wlo[ d ] = p[ d ] + 0.5; whi[ d ] = g.h[ d ] - 0.5 - p[ d ]; }
    }

    /// the neighbours within ring k, in the grid: offsets, plane offsets, flat indices
    void ring_planes( const std::vector<double> &psi, int a, int b, int c, int k, std::vector<int> &e, std::vector<double> &h, std::vector<SI> &j ) const {
        e.clear(); h.clear(); j.clear();
        const double p0 = psi[ g.idx( a, b, c ) ];
        // ( NEAREST FIRST, by |e|^2: the faces, then the edges, then the corners -- for speed, the cuts that matter come early. Any order
        // gives the same cell and the same integrals: `SumOfGaussians::cell_integrals` walks the faces as cycles, whatever the order of the cuts )
        for( int q = 1; q <= 3 * k * k; ++q )
            for( int ea = -k; ea <= k; ++ea ) for( int eb = -k; eb <= k; ++eb ) for( int ec = -k; ec <= k; ++ec ) {
                if( ea * ea + eb * eb + ec * ec != q ) continue;
                const int A = a + ea, Bb = b + eb, C = c + ec;
                if( A < 0 || Bb < 0 || C < 0 || A >= g.n[ 0 ] || Bb >= g.n[ 1 ] || C >= g.n[ 2 ] ) continue;
                const SI q = g.idx( A, Bb, C );
                e.push_back( ea ); e.push_back( eb ); e.push_back( ec );
                h.push_back( 0.5 * ( ea * ea + eb * eb + ec * ec + p0 - psi[ q ] ) );
                j.push_back( q );
            }
    }

    /// cell ( a, b, c ) at ring k: its volume; `weights`: its faces of positive direction into `op` ( the farther ones into `ex` ).
    /// `clipped`: it went through Cell3
    struct Scratch { sdotplan::Cell3 cl; std::vector<int> e, id; std::vector<double> h, area; std::vector<SI> j; };
    double cell( const std::vector<double> &psi, int a, int b, int c, int k, Scratch &sc, bool weights, std::vector<Op3::Extra> &ex, bool &clipped ) {
        static const Dirs3 dirs;
        double wlo[ 3 ], whi[ 3 ];
        walls( a, b, c, wlo, whi );
        const SI i = g.idx( a, b, c ), p = weights ? op.pad( a, b, c ) : 0;
        clipped = false;
        if( k == 1 ) {
            double H[ 27 ];
            offsets( psi, a, b, c, H );
            Cell3Out o;
            if( octant_cell( H, wlo, whi, o ) ) {
                if( weights )
                    for( int q = 0; q < 13; ++q ) {
                        const int *e = dirs.e[ q ], kd = dir3( e[ 0 ], e[ 1 ], e[ 2 ] );
                        op.w[ q * op.PP + p ] = H[ kd ] < OCT_INF ? T( o.area[ kd ] / ( 2 * std::sqrt( double( e[ 0 ] * e[ 0 ] + e[ 1 ] * e[ 1 ] + e[ 2 ] * e[ 2 ] ) ) ) ) : T( 0 );
                    }
                set_box( i, o.lo, o.hi );
                return o.vol;
            }
        }
        // by clipping
        clipped = true;
        ring_planes( psi, a, b, c, k, sc.e, sc.h, sc.j );
        const int ne = int( sc.j.size() );
        sc.id.resize( ne ); sc.area.resize( ne );
        for( int q = 0; q < ne; ++q ) sc.id[ q ] = q;
        double v = 0, wall[ 6 ];
        if( ! clip_cell( sc.cl, wlo, whi, ne, sc.e.data(), sc.h.data(), sc.id.data(), v, sc.area.data(), ne, wall ) )
            return std::numeric_limits<double>::quiet_NaN();
        {
            double lo[ 3 ] = { 0, 0, 0 }, hi[ 3 ] = { 0, 0, 0 };
            for( int q = 0; q < sc.cl.nv; ++q ) {
                const double x[ 3 ] = { sc.cl.x[ q ], sc.cl.y[ q ], sc.cl.z[ q ] };
                for( int d = 0; d < 3; ++d ) { lo[ d ] = q ? std::min( lo[ d ], x[ d ] ) : x[ d ]; hi[ d ] = q ? std::max( hi[ d ], x[ d ] ) : x[ d ]; }
            }
            set_box( i, lo, hi );
        }
        if( weights ) {
            for( int q = 0; q < 13; ++q ) op.w[ q * op.PP + p ] = T( 0 );
            for( int q = 0; q < ne; ++q ) {
                const int *e = sc.e.data() + 3 * q;
                bool flip;
                const int kd = std::max( { std::abs( e[ 0 ] ), std::abs( e[ 1 ] ), std::abs( e[ 2 ] ) } ) == 1 ? Dirs3::index_of( e[ 0 ], e[ 1 ], e[ 2 ], flip ) : -1;
                if( kd >= 0 && flip ) continue;          // ( the neighbour writes it )
                const T wv = T( sc.area[ q ] / ( 2 * std::sqrt( double( e[ 0 ] * e[ 0 ] + e[ 1 ] * e[ 1 ] + e[ 2 ] * e[ 2 ] ) ) ) );
                if( kd >= 0 ) op.w[ kd * op.PP + p ] = wv;
                else if( sc.j[ q ] > i && wv > 0 ) ex.push_back( { p, op.pad( sc.j[ q ] ), wv } );
            }
        }
        return v;
    }

    /// the 27 plane offsets of cell ( a, b, c ) ( `OCT_INF`: no seed )
    void offsets( const std::vector<double> &psi, int a, int b, int c, double *H ) const {
        const double p0 = psi[ g.idx( a, b, c ) ];
        for( int ea = -1; ea <= 1; ++ea ) for( int eb = -1; eb <= 1; ++eb ) for( int ec = -1; ec <= 1; ++ec ) {
            const int A = a + ea, Bb = b + eb, C = c + ec;
            H[ dir3( ea, eb, ec ) ] = A < 0 || Bb < 0 || C < 0 || A >= g.n[ 0 ] || Bb >= g.n[ 1 ] || C >= g.n[ 2 ] || ( ea | eb | ec ) == 0 ? OCT_INF
                                    : 0.5 * ( ea * ea + eb * eb + ec * ec + p0 - psi[ g.idx( A, Bb, C ) ] );
        }
    }

    // ---- THE ZONE CERTIFICATE ( as `GridNewton2D.h` ): the ring-k cells contain the true ones, so on a zone Z the sum of the volumes of their
    // pieces in Z exceeds | Z | exactly where one of them is wrong. Zones: cubes of side `zone_side` from the corner of the box. The cells that
    // touch a bad zone are built one ring further, and the bad zones summed again, until none is bad. Per cell: its ring, its box ( float,
    // widened: only to know which zones it touches )
    double zone_side = 8;
    const std::vector<double> *dbg_psi = nullptr;         // ( TEMPORARY )
    std::vector<unsigned char> lv;                       ///< the ring of each cell
    std::vector<float> bx;                               ///< 6 per cell: the box of the cell, relative to its seed ( lo, hi )
    std::unordered_map<SI,std::vector<Op3::Extra>> exmap;   ///< the faces beyond ring 1 of the cells built further

    void set_box( SI i, const double *lo, const double *hi ) {
        for( int d = 0; d < 3; ++d ) { bx[ 6 * i + d ] = float( lo[ d ] - 1e-6 - 1e-6 * std::abs( lo[ d ] ) ); bx[ 6 * i + 3 + d ] = float( hi[ d ] + 1e-6 + 1e-6 * std::abs( hi[ d ] ) ); }
    }
    int nz( int d ) const { return std::max( 1, int( std::ceil( g.h[ d ] / zone_side ) ) ); }
    SI zone_index( const int *z ) const { return ( SI( z[ 0 ] ) * nz( 1 ) + z[ 1 ] ) * nz( 2 ) + z[ 2 ]; }
    /// the zones a cell touches, along each axis: [ z0, z1 ]
    void zone_range( int a, int b, int c, SI i, int *z0, int *z1 ) const {
        const int p[ 3 ] = { a, b, c };
        for( int d = 0; d < 3; ++d ) {
            // ( in double: the box is float RELATIVE to the seed, where its rounding is small; added to the index in float it would lose a
            // sliver past a zone line -- 48 + -0.500002f is 47.5f )
            z0[ d ] = std::clamp( int( std::floor( ( double( p[ d ] ) + double( bx[ 6 * i + d ] ) + 0.5 ) / zone_side ) ), 0, nz( d ) - 1 );
            z1[ d ] = std::clamp( int( std::floor( ( double( p[ d ] ) + double( bx[ 6 * i + 3 + d ] ) + 0.5 ) / zone_side ) ), 0, nz( d ) - 1 );
        }
    }
    double zone_volume( const int *z ) const {
        double v = 1;
        for( int d = 0; d < 3; ++d ) { const double lo = -0.5 + z[ d ] * zone_side, hi = std::min( lo + zone_side, g.h[ d ] - 0.5 ); v *= std::max( 0.0, hi - lo ); }
        return v;
    }
    /// the volume of the cell of seed ( a, b, c ) at its ring in zone z
    double piece( const std::vector<double> &psi, int a, int b, int c, SI i, const int *z, Scratch &sc ) const {
        double wlo[ 3 ], whi[ 3 ], lo[ 3 ], hi[ 3 ];
        walls( a, b, c, wlo, whi );
        const int p[ 3 ] = { a, b, c };
        for( int d = 0; d < 3; ++d ) { lo[ d ] = -0.5 + z[ d ] * zone_side - p[ d ]; hi[ d ] = std::min( -0.5 + ( z[ d ] + 1 ) * zone_side, g.h[ d ] - 0.5 ) - p[ d ]; }
        double v_oct = std::numeric_limits<double>::quiet_NaN();
        if( lv[ i ] == 1 ) {
            double H[ 27 ], v;
            offsets( psi, a, b, c, H );
            if( octant_piece( H, wlo, whi, lo, hi, v ) ) {
                static const bool zdbg = std::getenv( "SDOT_GRID3_ZDBG" );
                if( ! zdbg ) return v;
                v_oct = v;
            }
        }
        // ( by clipping, the walls of the zone with those of the box )
        Scratch &s2 = const_cast<Scratch &>( sc );
        ring_planes( psi, a, b, c, lv[ i ], s2.e, s2.h, s2.j );
        const int ne = int( s2.j.size() );
        s2.id.assign( ne, -1 );
        double wl[ 3 ], wh[ 3 ];
        for( int d = 0; d < 3; ++d ) { wl[ d ] = std::min( wlo[ d ], -lo[ d ] ); wh[ d ] = std::min( whi[ d ], hi[ d ] ); if( ! ( -wl[ d ] < wh[ d ] ) ) return 0.0; }
        s2.area.resize( 1 );
        double v = 0, wall[ 6 ];
        if( ! clip_cell( s2.cl, wl, wh, ne, s2.e.data(), s2.h.data(), s2.id.data(), v, s2.area.data(), 0, wall ) ) return std::numeric_limits<double>::quiet_NaN();
        if( v_oct == v_oct && std::abs( v_oct - v ) > 1e-10 ) {
            static std::atomic<int> nb_bad{ 0 };
            if( nb_bad++ < 5 ) std::printf( "    piece mismatch: cell ( %d %d %d ) zone ( %d %d %d ): octants %.12f, clip %.12f\n", a, b, c, z[ 0 ], z[ 1 ], z[ 2 ], v_oct, v );
        }
        return v;
    }
    /// the sums of the pieces of the cells in the zones `zl` ( all when empty ): `E` per zone
    void zone_sums( const std::vector<double> &psi, const std::vector<char> &which, std::vector<double> &E ) {
        const SI nzt = SI( nz( 0 ) ) * nz( 1 ) * nz( 2 );
        std::vector<std::vector<double>> Et( std::max( par.nt, 1 ), std::vector<double>( nzt, 0.0 ) ), Tt( std::max( par.nt, 1 ), std::vector<double>( nzt, 0.0 ) );
        par.slices( g.n[ 0 ], g.size() * 4, [&]( int a0, int a1, int t ) {
            Scratch sc;
            std::vector<double> &Ez = Et[ t ], &Tz = Tt[ t ];
            for( int a = a0; a < a1; ++a ) for( int b = 0; b < g.n[ 1 ]; ++b ) for( int c = 0; c < g.n[ 2 ]; ++c ) {
                const SI i = g.idx( a, b, c );
                int z0[ 3 ], z1[ 3 ];
                zone_range( a, b, c, i, z0, z1 );
                bool any = which.empty();
                if( ! any )
                    for( int x = z0[ 0 ]; x <= z1[ 0 ] && ! any; ++x ) for( int y = z0[ 1 ]; y <= z1[ 1 ] && ! any; ++y ) for( int w = z0[ 2 ]; w <= z1[ 2 ] && ! any; ++w ) {
                        const int z[ 3 ] = { x, y, w };
                        any = which[ zone_index( z ) ];
                    }
                if( ! any ) continue;
                static const bool zdbg = std::getenv( "SDOT_GRID3_ZDBG" );
                if( zdbg && lv[ i ] == 1 ) {
                    // ( the box of the cell against its clipped vertices )
                    double wlo[ 3 ], whi[ 3 ];
                    walls( a, b, c, wlo, whi );
                    ring_planes( psi, a, b, c, 1, sc.e, sc.h, sc.j );
                    const int ne = int( sc.j.size() );
                    sc.id.assign( ne, -1 );
                    bool empty;
                    if( build_clip( sc.cl, wlo, whi, ne, sc.e.data(), sc.h.data(), sc.id.data(), empty ) && ! empty )
                        for( int v = 0; v < sc.cl.nv; ++v ) {
                            const double x[ 3 ] = { sc.cl.x[ v ], sc.cl.y[ v ], sc.cl.z[ v ] };
                            for( int d = 0; d < 3; ++d )
                                if( x[ d ] < bx[ 6 * i + d ] - 1e-9 || x[ d ] > bx[ 6 * i + 3 + d ] + 1e-9 ) {
                                    static std::atomic<int> nb_out{ 0 };
                                    if( nb_out++ < 5 ) std::printf( "    box miss: cell ( %d %d %d ) axis %d: vertex %.6f, box [ %.6f, %.6f ]\n", a, b, c, d, x[ d ], bx[ 6 * i + d ], bx[ 6 * i + 3 + d ] );
                                }
                        }
                }
                // ( the rounding of a cell: its coordinates relative to its seed reach r, its volume and pieces are sums of products of three
                // of them, so eps r^3 -- a cell several units from its seed, as the solution puts them on contrasted masses )
                double r = 1;
                for( int d = 0; d < 6; ++d ) r = std::max( r, std::abs( double( bx[ 6 * i + d ] ) ) );
                const double tc = 1e-14 * r * r * r;
                for( int x = z0[ 0 ]; x <= z1[ 0 ]; ++x ) for( int y = z0[ 1 ]; y <= z1[ 1 ]; ++y ) for( int w = z0[ 2 ]; w <= z1[ 2 ]; ++w ) {
                    const int z[ 3 ] = { x, y, w };
                    Tz[ zone_index( z ) ] += tc;
                }
                if( z0[ 0 ] == z1[ 0 ] && z0[ 1 ] == z1[ 1 ] && z0[ 2 ] == z1[ 2 ] ) { Ez[ zone_index( z0 ) ] += vol[ i ]; continue; }
                // ( two zones: the one of the seed by a piece, the other by difference )
                const int nzc = ( z1[ 0 ] - z0[ 0 ] + 1 ) * ( z1[ 1 ] - z0[ 1 ] + 1 ) * ( z1[ 2 ] - z0[ 2 ] + 1 );
                if( nzc == 2 ) {
                    const int zs[ 3 ] = { std::clamp( int( std::floor( ( a + 0.5 ) / zone_side ) ), z0[ 0 ], z1[ 0 ] ), std::clamp( int( std::floor( ( b + 0.5 ) / zone_side ) ), z0[ 1 ], z1[ 1 ] ),
                                          std::clamp( int( std::floor( ( c + 0.5 ) / zone_side ) ), z0[ 2 ], z1[ 2 ] ) };
                    const int zo[ 3 ] = { zs[ 0 ] == z0[ 0 ] ? z1[ 0 ] : z0[ 0 ], zs[ 1 ] == z0[ 1 ] ? z1[ 1 ] : z0[ 1 ], zs[ 2 ] == z0[ 2 ] ? z1[ 2 ] : z0[ 2 ] };
                    const double ps = piece( psi, a, b, c, i, zs, sc );
                    Ez[ zone_index( zs ) ] += ps;
                    Ez[ zone_index( zo ) ] += vol[ i ] - ps;
                    continue;
                }
                for( int x = z0[ 0 ]; x <= z1[ 0 ]; ++x ) for( int y = z0[ 1 ]; y <= z1[ 1 ]; ++y ) for( int w = z0[ 2 ]; w <= z1[ 2 ]; ++w ) {
                    const int z[ 3 ] = { x, y, w };
                    Ez[ zone_index( z ) ] += piece( psi, a, b, c, i, z, sc );
                }
            }
        } );
        E.assign( nzt, 0.0 ); ztol.assign( nzt, 0.0 );
        for( auto &x : Et ) for( SI q = 0; q < nzt; ++q ) E[ q ] += x[ q ];
        for( auto &x : Tt ) for( SI q = 0; q < nzt; ++q ) ztol[ q ] += x[ q ];
    }
    std::vector<double> ztol;                            ///< the tolerance of each zone of the last table
    /// the bad zones of a table ( `which`: the zones it covers, all when empty )
    SI bad_zones( const std::vector<double> &E, const std::vector<char> &which, std::vector<char> &bad ) const {
        const SI nzt = SI( E.size() );
        bad.assign( nzt, 0 );
        SI nb = 0;
        static const bool dbg = std::getenv( "SDOT_GRID3_ZDBG" );
        double worst = 0; SI wq = -1;
        for( SI q = 0; q < nzt; ++q ) {
            if( ! which.empty() && ! which[ q ] ) continue;
            const int z[ 3 ] = { int( q / nz( 2 ) / nz( 1 ) ), int( q / nz( 2 ) % nz( 1 ) ), int( q % nz( 2 ) ) };
            const double V = zone_volume( z );
            bad[ q ] = ! ( std::abs( E[ q ] - V ) <= 1e-12 * V + 1e-12 + ztol[ q ] );
            nb += bad[ q ];
            if( dbg && std::abs( E[ q ] - V ) > worst ) { worst = std::abs( E[ q ] - V ); wq = q; }
        }
        if( dbg && nb && wq >= 0 ) {
            // ( brute force: every cell's clipped piece in the worst zone )
            const int z[ 3 ] = { int( wq / nz( 2 ) / nz( 1 ) ), int( wq / nz( 2 ) % nz( 1 ) ), int( wq % nz( 2 ) ) };
            Scratch sc;
            double sum = 0, sum_sel = 0; int nsel = 0, nall = 0;
            for( int a = 0; a < g.n[ 0 ]; ++a ) for( int b = 0; b < g.n[ 1 ]; ++b ) for( int c = 0; c < g.n[ 2 ]; ++c ) {
                const SI i = g.idx( a, b, c );
                const unsigned char keep = lv[ i ];
                const_cast<Eval3 *>( this )->lv[ i ] = 3;           // ( the clipped piece at ring 3 )
                const double v = piece( *dbg_psi, a, b, c, i, z, sc );
                const_cast<Eval3 *>( this )->lv[ i ] = keep;
                if( v > 1e-14 ) {
                    sum += v; ++nall;
                    int z0[ 3 ], z1[ 3 ];
                    zone_range( a, b, c, i, z0, z1 );
                    const bool in = z0[ 0 ] <= z[ 0 ] && z[ 0 ] <= z1[ 0 ] && z0[ 1 ] <= z[ 1 ] && z[ 1 ] <= z1[ 1 ] && z0[ 2 ] <= z[ 2 ] && z[ 2 ] <= z1[ 2 ];
                    if( in ) { sum_sel += v; ++nsel; }
                    else std::printf( "      cell ( %d %d %d ) has %.3e in the zone but its box says not: box %.4f %.4f %.4f / %.4f %.4f %.4f\n", a, b, c, v,
                                      bx[ 6 * i ], bx[ 6 * i + 1 ], bx[ 6 * i + 2 ], bx[ 6 * i + 3 ], bx[ 6 * i + 4 ], bx[ 6 * i + 5 ] );
                }
            }
            std::printf( "    brute force on zone %lld: %d cells, sum %.12f ( the boxes select %d, %.12f ), V %.1f, table %.12f\n", ( long long ) wq, nall, sum, nsel, sum_sel, zone_volume( z ), E[ wq ] );
            // ( what the table adds for each cell, against the ring-3 piece )
            int shown = 0;
            for( int a = 0; a < g.n[ 0 ]; ++a ) for( int b = 0; b < g.n[ 1 ]; ++b ) for( int c = 0; c < g.n[ 2 ]; ++c ) {
                const SI i = g.idx( a, b, c );
                int z0[ 3 ], z1[ 3 ];
                zone_range( a, b, c, i, z0, z1 );
                if( ! ( z0[ 0 ] <= z[ 0 ] && z[ 0 ] <= z1[ 0 ] && z0[ 1 ] <= z[ 1 ] && z[ 1 ] <= z1[ 1 ] && z0[ 2 ] <= z[ 2 ] && z[ 2 ] <= z1[ 2 ] ) ) continue;
                const int nzc = ( z1[ 0 ] - z0[ 0 ] + 1 ) * ( z1[ 1 ] - z0[ 1 ] + 1 ) * ( z1[ 2 ] - z0[ 2 ] + 1 );
                double tv;
                if( nzc == 1 ) tv = vol[ i ];
                else if( nzc == 2 ) {
                    const int zs[ 3 ] = { std::clamp( int( std::floor( ( a + 0.5 ) / zone_side ) ), z0[ 0 ], z1[ 0 ] ), std::clamp( int( std::floor( ( b + 0.5 ) / zone_side ) ), z0[ 1 ], z1[ 1 ] ),
                                          std::clamp( int( std::floor( ( c + 0.5 ) / zone_side ) ), z0[ 2 ], z1[ 2 ] ) };
                    const double ps = piece( *dbg_psi, a, b, c, i, zs, sc );
                    tv = ( zs[ 0 ] == z[ 0 ] && zs[ 1 ] == z[ 1 ] && zs[ 2 ] == z[ 2 ] ) ? ps : vol[ i ] - ps;
                } else tv = piece( *dbg_psi, a, b, c, i, z, sc );
                const unsigned char keep = lv[ i ];
                const_cast<Eval3 *>( this )->lv[ i ] = 3;
                const double v3 = piece( *dbg_psi, a, b, c, i, z, sc );
                const_cast<Eval3 *>( this )->lv[ i ] = keep;
                if( std::abs( tv - v3 ) > 1e-10 && shown++ < 6 ) {
                    std::printf( "      cell ( %d %d %d ) ring %d, %d zones: table %.12f, ring 3 %.12f, vol %.12f; box %.6f %.6f %.6f / %.6f %.6f %.6f, zones %d-%d %d-%d %d-%d\n", a, b, c, int( keep ), nzc, tv, v3, vol[ i ],
                                 bx[ 6 * i ], bx[ 6 * i + 1 ], bx[ 6 * i + 2 ], bx[ 6 * i + 3 ], bx[ 6 * i + 4 ], bx[ 6 * i + 5 ], z0[ 0 ], z1[ 0 ], z0[ 1 ], z1[ 1 ], z0[ 2 ], z1[ 2 ] );
                    if( shown == 1 ) {
                        double tot = 0;
                        for( int x = -1; x <= 1; ++x ) for( int y = -1; y <= 1; ++y ) for( int w = -1; w <= 1; ++w ) {
                            const int zz[ 3 ] = { z[ 0 ] + x, z[ 1 ] + y, z[ 2 ] + w };
                            if( zz[ 0 ] < 0 || zz[ 1 ] < 0 || zz[ 2 ] < 0 || zz[ 0 ] >= nz( 0 ) || zz[ 1 ] >= nz( 1 ) || zz[ 2 ] >= nz( 2 ) ) continue;
                            const_cast<Eval3 *>( this )->lv[ i ] = 3;
                            const double vv = piece( *dbg_psi, a, b, c, i, zz, sc );
                            const_cast<Eval3 *>( this )->lv[ i ] = keep;
                            tot += vv;
                            if( vv > 1e-14 ) std::printf( "        zone ( %d %d %d ): %.12f\n", zz[ 0 ], zz[ 1 ], zz[ 2 ], vv );
                        }
                        std::printf( "        sum of the pieces %.12f\n", tot );
                    }
                }
            }
        }
        if( dbg && nb ) std::printf( "    zones %d x %d x %d: %lld bad, the worst %lld: E - V = %.3e ( V %.1f )\n", nz( 0 ), nz( 1 ), nz( 2 ), ( long long ) nb, ( long long ) wq,
                                     E[ wq ] - [ & ] { const int z[ 3 ] = { int( wq / nz( 2 ) / nz( 1 ) ), int( wq / nz( 2 ) % nz( 1 ) ), int( wq % nz( 2 ) ) }; return zone_volume( z ); }(),
                                     [ & ] { const int z[ 3 ] = { int( wq / nz( 2 ) / nz( 1 ) ), int( wq / nz( 2 ) % nz( 1 ) ), int( wq % nz( 2 ) ) }; return zone_volume( z ); }() );
        return nb;
    }

    /// every cell at ring 1, the zone table, then the cells of the bad zones one ring further until no zone is bad. `false`: some still bad
    /// at `max_ring`
    bool eval( const std::vector<double> &psi, bool weights ) {
        const SI n = g.size();
        vol.resize( n ); lv.assign( n, 1 ); bx.resize( 6 * n ); exmap.clear();
        if( weights && ( op.n[ 0 ] != g.n[ 0 ] || op.n[ 1 ] != g.n[ 1 ] || op.n[ 2 ] != g.n[ 2 ] ) ) op.resize( g.n );
        const double tg0 = now_ms();
        ++c_evals;
        struct Done { Eval3 &e; double t0; ~Done() { e.c_ms += now_ms() - t0; } } done{ *this, tg0 };
        // ring 1, every cell
        std::atomic<SI> clips{ 0 };
        par.slices( g.n[ 0 ], n, [&]( int a0, int a1, int ) {
            Scratch sc;
            std::vector<Op3::Extra> ex;
            SI cl = 0;
            for( int a = a0; a < a1; ++a ) for( int b = 0; b < g.n[ 1 ]; ++b ) for( int c = 0; c < g.n[ 2 ]; ++c ) {
                bool clipped;
                vol[ g.idx( a, b, c ) ] = cell( psi, a, b, c, 1, sc, weights, ex, clipped );
                cl += clipped;
            }
            clips += cl;
        } );
        nb_clip = clips;
        c_clip1 += nb_clip; c_formula += n - nb_clip;
        // the zone table, then the rounds
        std::vector<double> E;
        std::vector<char> which, bad;
        dbg_psi = &psi;
        zone_sums( psi, which, E );
        SI nbad = bad_zones( E, which, bad );
        excess = 0;
        for( double e : E ) excess += e;
        excess -= g.volume();
        ring = 1;
        if( nbad ) ++c_failed1;
        for( int k = 2; nbad && k <= max_ring; ++k ) {
            // the cells that touch a bad zone, at ring k
            std::vector<SI> todo;
            for( int a = 0; a < g.n[ 0 ]; ++a ) for( int b = 0; b < g.n[ 1 ]; ++b ) for( int c = 0; c < g.n[ 2 ]; ++c ) {
                const SI i = g.idx( a, b, c );
                if( lv[ i ] >= k ) continue;
                int z0[ 3 ], z1[ 3 ];
                zone_range( a, b, c, i, z0, z1 );
                bool any = false;
                for( int x = z0[ 0 ]; x <= z1[ 0 ] && ! any; ++x ) for( int y = z0[ 1 ]; y <= z1[ 1 ] && ! any; ++y ) for( int w = z0[ 2 ]; w <= z1[ 2 ] && ! any; ++w ) {
                    const int z[ 3 ] = { x, y, w };
                    any = bad[ zone_index( z ) ];
                }
                if( any ) todo.push_back( i );
            }
            std::vector<std::vector<Op3::Extra>> exs( todo.size() );
            par.slices( int( todo.size() ), SI( todo.size() ) * 30 * k * k, [&]( int q0, int q1, int ) {
                Scratch sc;
                for( int q = q0; q < q1; ++q ) {
                    const SI i = todo[ q ];
                    const int a = int( i / g.n[ 2 ] / g.n[ 1 ] ), b = int( i / g.n[ 2 ] % g.n[ 1 ] ), c = int( i % g.n[ 2 ] );
                    bool clipped;
                    vol[ i ] = cell( psi, a, b, c, k, sc, weights, exs[ q ], clipped );
                    lv[ i ] = ( unsigned char )( k );
                }
            } );
            for( size_t q = 0; q < todo.size(); ++q ) exmap[ todo[ q ] ] = std::move( exs[ q ] );
            c_ring += SI( todo.size() );
            ring = k;
            which = bad;
            zone_sums( psi, which, E );
            nbad = bad_zones( E, which, bad );
        }
        if( nbad ) return false;
        // the faces beyond ring 1
        op.extras.clear();
        if( weights ) {
            std::vector<SI> keys;
            for( auto &kv : exmap ) keys.push_back( kv.first );
            std::sort( keys.begin(), keys.end() );
            for( SI i : keys ) op.extras.insert( op.extras.end(), exmap[ i ].begin(), exmap[ i ].end() );
        }
        if constexpr ( unit ) mass = vol;
        else if( ! density( psi, weights ) ) return false;
        if( weights ) op.finish();
        return true;
    }

    /// the masses and H by sdot's cells, built from the neighbours within the ring of each cell ( where the zones certified it )
    bool density( const std::vector<double> &psi, bool weights ) {
        if constexpr ( ! unit ) {
            static const Dirs3 dirs;
            const SI n = g.size();
            mass.resize( n );
            for( Integ &ig : integ ) ig.bind( psi.data() );
            std::vector<std::vector<Op3::Extra>> exs( integ.size() );
            std::vector<std::vector<sdotplan::Facet>> rows( integ.size() );
            std::atomic<bool> bad{ false };
            if( weights ) { op.extras.clear(); std::fill( op.w.begin(), op.w.end(), T( 0 ) ); }
            par.slices( g.n[ 0 ], n * 200, [&]( int a0, int a1, int t ) {
                Integ &ig = integ[ t ];
                std::vector<int> e, ranks;
                std::vector<double> h;
                std::vector<SI> j;
                for( int a = a0; a < a1; ++a ) for( int b = 0; b < g.n[ 1 ]; ++b ) for( int c = 0; c < g.n[ 2 ]; ++c ) {
                    const SI i = g.idx( a, b, c ), p = weights ? op.pad( a, b, c ) : 0;
                    ring_planes( psi, a, b, c, lv[ i ], e, h, j );
                    ranks.assign( j.begin(), j.end() );
                    double m = 0;
                    const bool ok = ig.cell( i, ranks.data(), int( ranks.size() ), m, [&]( SI q, double cij ) {
                        if( keep_rows && cij > 0 ) rows[ t ].push_back( { i, q, cij } );
                        if( ! weights || ! ( cij > 0 ) ) return;
                        const int qc = int( q % g.n[ 2 ] ), qb = int( q / g.n[ 2 ] % g.n[ 1 ] ), qa = int( q / g.n[ 2 ] / g.n[ 1 ] );
                        const int ea = qa - a, eb = qb - b, ec = qc - c;
                        bool flip;
                        const int kd = std::max( { std::abs( ea ), std::abs( eb ), std::abs( ec ) } ) == 1 ? Dirs3::index_of( ea, eb, ec, flip ) : -1;
                        if( kd >= 0 ) { if( ! flip ) op.w[ kd * op.PP + p ] = T( cij ); }
                        else if( q > i ) exs[ t ].push_back( { p, op.pad( q ), T( cij ) } );
                    } );
                    if( ! ok ) bad = true;
                    mass[ i ] = m;
                    static const SI dbg_cell = std::getenv( "SDOT_GRID3_CELL" ) ? std::atoll( std::getenv( "SDOT_GRID3_CELL" ) ) : -1;
                    if( i == dbg_cell ) {
                        std::vector<int> e2; std::vector<double> h2; std::vector<SI> j2;
                        ring_planes( psi, a, b, c, 2, e2, h2, j2 );
                        std::vector<int> r2( j2.begin(), j2.end() );
                        double m2 = 0;
                        ig.cell( i, r2.data(), int( r2.size() ), m2, []( SI, double ) {} );
                        std::printf( "    cell %lld ( %d %d %d ), level %d x %d x %d, ring %d: %zu ranks, mass %.12f; with ring 2 ( %zu ranks ) %.12f; volume %.12f; cap %lld; psi %.17g\n",
                                     ( long long ) i, a, b, c, g.n[ 0 ], g.n[ 1 ], g.n[ 2 ], int( lv[ i ] ), ranks.size(), m, r2.size(), m2, vol[ i ], ( long long ) ig.cap, psi[ i ] );
                        {
                            std::vector<double> pq = psi;
                            Integ ig2 = ig;
                            ig2.bind( pq.data() );
                            std::printf( "      own psi + k 2e-7:" );
                            for( int k = -5; k <= 5; ++k ) {
                                pq[ i ] = psi[ i ] + k * 2e-7;
                                double mk = 0;
                                ig2.cell( i, ranks.data(), int( ranks.size() ), mk, []( SI, double ) {} );
                                std::printf( " %.12f", mk );
                            }
                            std::printf( "\n" );
                        }
                        if( const char *dp = std::getenv( "SDOT_GRID3_FD_DUMP" ) ) {
                            const std::string base = std::string( dp ) + "_" + std::to_string( g.n[ 0 ] );
                            if( FILE *f = std::fopen( ( base + "_cellpsi.bin" ).c_str(), "wb" ) ) { std::fwrite( psi.data(), 8, psi.size(), f ); std::fclose( f ); }
                        }
                    }
                }
            } );
            for( auto &x : exs ) op.extras.insert( op.extras.end(), x.begin(), x.end() );
            rowfac.clear();
            if( keep_rows ) {                            // ( by row, the rows of a slice in order: sorted by i, stably )
                for( auto &x : rows ) rowfac.insert( rowfac.end(), x.begin(), x.end() );
                std::stable_sort( rowfac.begin(), rowfac.end(), []( const sdotplan::Facet &x, const sdotplan::Facet &y ) { return x.i < y.i; } );
            }
            integ_failed = bad;
            return ! bad;
        }
        return true;
    }

    struct SliceOut { int a0; std::vector<Op3::Extra> ex; SI clips; };
    std::vector<SliceOut> slices_out;
    std::mutex mtx;
};

/// psi on an ( m0, m1, m2 ) grid -> ( n0, n1, n2 ), the next finer level ( n = 2 m or 2 m - 1 per axis ), by separable cubic Lagrange
/// interpolation ( fewer points along an axis of fewer than 4 coarse cells ): the fine centre a at ( a - 1/2 ) / 2, psi_f = 4 psi_c
inline std::vector<double> refine_psi3( const int *m, const std::vector<double> &pc, const int *n ) {
    struct Axis { std::vector<int> j0; std::vector<std::array<double,4>> w; int K; };
    auto axis = []( int mm, int nn ) {
        Axis ax;
        ax.K = std::min( std::getenv( "SDOT_GRID3_LINEAR_REFINE" ) ? 2 : 4, mm );
        ax.j0.resize( nn ); ax.w.resize( nn );
        for( int a = 0; a < nn; ++a ) {
            const double u = ( a - 0.5 ) / 2;
            ax.j0[ a ] = std::clamp( int( std::floor( u ) ) - 1, 0, mm - ax.K );
            for( int k = 0; k < 4; ++k ) {
                double l = k < ax.K ? 1.0 : 0.0;
                for( int q = 0; q < ax.K && k < ax.K; ++q ) if( q != k ) l *= ( u - ax.j0[ a ] - q ) / double( k - q );
                ax.w[ a ][ k ] = l;
            }
        }
        return ax;
    };
    // one axis at a time: ( s0, s1, s2 ) -> the same with axis d at its fine size
    std::vector<double> cur = pc;
    int s[ 3 ] = { m[ 0 ], m[ 1 ], m[ 2 ] };
    for( int d = 0; d < 3; ++d ) {
        const Axis ax = axis( m[ d ], n[ d ] );
        int t[ 3 ] = { s[ 0 ], s[ 1 ], s[ 2 ] };
        t[ d ] = n[ d ];
        std::vector<double> nxt( SI( t[ 0 ] ) * t[ 1 ] * t[ 2 ] );
        for( int a = 0; a < t[ 0 ]; ++a ) for( int b = 0; b < t[ 1 ]; ++b ) for( int c = 0; c < t[ 2 ]; ++c ) {
            const int p[ 3 ] = { a, b, c };
            double v = 0;
            for( int k = 0; k < ax.K; ++k ) {
                int q[ 3 ] = { a, b, c };
                q[ d ] = ax.j0[ p[ d ] ] + k;
                v += ax.w[ p[ d ] ][ k ] * cur[ ( SI( q[ 0 ] ) * s[ 1 ] + q[ 1 ] ) * s[ 2 ] + q[ 2 ] ];
            }
            nxt[ ( SI( a ) * t[ 1 ] + b ) * t[ 2 ] + c ] = v;
        }
        cur.swap( nxt );
        s[ d ] = n[ d ];
    }
    for( double &v : cur ) v *= 4;
    return cur;
}

/// DAMPED NEWTON on one level: `target` in index units ( summing to the volume of the box ), `psi` start on input, solution on output
template<class Integ>
inline void newton3( Eval3<Integ> &ev, const std::vector<double> &target, std::vector<double> &psi, double tol_rel, double tol_abs, const Options &o, Stats &st ) {
    const SI n = ev.g.size();
    auto t0 = now_ms();
    if( ! ev.eval( psi, true ) ) { st.status = 6; return; }
    st.t_diag += ( now_ms() - t0 ) / 1e3; ++st.nb_diag;
    // THE EMPTY CELLS OF THE START ( the cubic refinement of a contrasted coarse solve overshoots ): each raised just above what its ring-1
    // neighbours ask, so that it holds some volume -- H has no row there otherwise, and Newton needs every cell
    for( int round = 0; round < 20; ++round ) {
        const Dims3 &g = ev.g;
        std::vector<SI> empty;
        for( SI i = 0; i < n; ++i ) if( ! ( ev.vol[ i ] > 1e-6 * target[ i ] ) ) empty.push_back( i );
        if( empty.empty() ) break;
        // ( each alone, the others as they are: psi_i raised by steps doubling from 1/16 until its ring-1 cell holds a hundredth of its target )
        typename Eval3<Integ>::Scratch sc;
        std::vector<Op3::Extra> ex;
        for( SI i : empty ) {
            const int a = int( i / g.n[ 2 ] / g.n[ 1 ] ), b = int( i / g.n[ 2 ] % g.n[ 1 ] ), c = int( i % g.n[ 2 ] );
            const double p0 = psi[ i ];
            for( double dp = 1.0 / 16; dp < 1e6; dp *= 2 ) {
                psi[ i ] = p0 + dp;
                bool clipped;
                const double v = ev.cell( psi, a, b, c, 1, sc, false, ex, clipped );
                if( v > 1e-2 * target[ i ] ) break;
            }
        }
        ++st.nb_backtracks;
        if( std::getenv( "SDOT_SOLVE_TRACE" ) ) std::printf( "  ( %zu empty cells raised )\n", empty.size() );
        if( ! ev.eval( psi, true ) ) { st.status = 6; return; }
        ++st.nb_diag;
    }
    // ( the targets scaled to what the cells hold: their sum and the box differ by rounding and by the certificate's tolerance, and the
    // laplacian cannot move a sum -- the gauge cell would hold it all )
    // THE RESIDUAL IN THE RANGE of the laplacian: its mean taken out ( compensated sums ), else the rounding of the sums over the cells
    // ( 1e-9 to 1e-8 at 262k cells ) would land on the gauge cell, which no step can move
    auto ksum = []( SI m, auto &&f ) { long double s = 0; for( SI i = 0; i < m; ++i ) s += f( i ); return s; };
    const long double st_sum = ksum( n, [&]( SI i ) { return ( long double ) target[ i ]; } );
    std::vector<double> rv( n );                         // ( target - volume, in the range )
    auto res = [&]( double &rel, double &ab, double &l2 ) {
        const long double scale = ksum( n, [&]( SI i ) { return ( long double ) ev.mass[ i ]; } ) / st_sum;
        for( SI i = 0; i < n; ++i ) rv[ i ] = double( scale * target[ i ] - ev.mass[ i ] );
        const double mean = double( ksum( n, [&]( SI i ) { return ( long double ) rv[ i ]; } ) / n );
        rel = 0; ab = 0; l2 = 0;
        for( SI i = 0; i < n; ++i ) { rv[ i ] -= mean; const double d = std::abs( rv[ i ] ); rel = std::max( rel, d / double( scale * target[ i ] ) ); ab = std::max( ab, d ); l2 += d * d; }
        l2 = std::sqrt( l2 );
    };
    double rel, ab, l2;
    res( rel, ab, l2 );
    if( st.residual0 < 0 ) st.residual0 = rel;
    double mmin = *std::min_element( ev.mass.begin(), ev.mass.end() ), tmin = *std::min_element( target.begin(), target.end() );
    const double eps0 = 0.5 * std::min( mmin, tmin );
    sdotplan::LinearOptions lo;
    lo.tol = o.cg_rtol;
    // ( TEMPORARY, the skeleton: SDOT_GRID3_LIN = tents ( default ), jacobi, mg )
    const char *lin_env = std::getenv( "SDOT_GRID3_LIN" );
    const int lin = ! lin_env || std::string( lin_env ) == "tents" ? 0 : std::string( lin_env ) == "jacobi" ? 1 : 2;
    std::unique_ptr<sdotplan::LinearSolver> solver = n > 1 && lin == 2 ? sdotplan::linear_solver( sdotplan::Lin::MG, n, 3, lo ) : nullptr;
    Tents3 tents;
    double t_build = 0;
    static const bool dbg_newton = std::getenv( "SDOT_GRID3_NEWTON" );
    std::vector<double> b( n ), d( n ), trial( n );
    if( std::getenv( "SDOT_GRID3_FD" ) && n > 1000 ) {
        // ( TEMPORARY: H against finite differences of the masses, along a random direction )
        std::vector<double> dir( n ), pp( n ), mp, mm;
        std::uint64_t sd = 12345;
        for( SI i = 0; i < n; ++i ) { sd = sd * 6364136223846793005ull + 1442695040888963407ull; dir[ i ] = double( sd >> 11 ) * 0x1.0p-53 - 0.5; }
        const double eps = std::atof( std::getenv( "SDOT_GRID3_FD" ) );
        std::vector<T> xp( ev.op.PP, T( 0 ) ), yp( ev.op.PP, T( 0 ) );
        for( int a = 0; a < ev.g.n[ 0 ]; ++a ) for( int b = 0; b < ev.g.n[ 1 ]; ++b ) for( int c = 0; c < ev.g.n[ 2 ]; ++c ) xp[ ev.op.pad( a, b, c ) ] = T( dir[ ev.g.idx( a, b, c ) ] );
        ev.op.apply( xp.data(), yp.data() );
        if( const char *dp = std::getenv( "SDOT_GRID3_FD_DUMP" ) ) {   // ( psi and the direction, for an isolated look )
            const std::string base = std::string( dp ) + "_" + std::to_string( ev.g.n[ 0 ] );
            if( FILE *f = std::fopen( ( base + "_psi.bin" ).c_str(), "wb" ) ) { std::fwrite( psi.data(), 8, n, f ); std::fclose( f ); }
            if( FILE *f = std::fopen( ( base + "_dir.bin" ).c_str(), "wb" ) ) { std::fwrite( dir.data(), 8, n, f ); std::fclose( f ); }
        }
        for( SI i = 0; i < n; ++i ) pp[ i ] = psi[ i ] + eps * dir[ i ];
        ev.eval( pp, false ); mp = ev.mass;
        for( SI i = 0; i < n; ++i ) pp[ i ] = psi[ i ] - eps * dir[ i ];
        ev.eval( pp, false ); mm = ev.mass;
        double worst = 0; SI wi = 0;
        for( int a = 0; a < ev.g.n[ 0 ]; ++a ) for( int b = 0; b < ev.g.n[ 1 ]; ++b ) for( int c = 0; c < ev.g.n[ 2 ]; ++c ) {
            const SI i = ev.g.idx( a, b, c );
            const double fd = ( mp[ i ] - mm[ i ] ) / ( 2 * eps ), hd = yp[ ev.op.pad( a, b, c ) ];
            const double e = std::abs( fd - hd ) / ( std::abs( fd ) + std::abs( hd ) + 1e-300 );
            if( e > worst ) { worst = e; wi = i; }
        }
        const SI i = wi;
        {
            const int a = int( i / ev.g.n[ 2 ] / ev.g.n[ 1 ] ), b = int( i / ev.g.n[ 2 ] % ev.g.n[ 1 ] ), c = int( i % ev.g.n[ 2 ] );
            std::printf( "    FD check ( eps %g ): worst relative gap %.3e at cell ( %d, %d, %d ), ring %d: fd %.6e, H dir %.6e, mass %.6e, volume %.6e, diag %.6e\n", eps, worst, a, b, c,
                         int( ev.lv[ i ] ), ( mp[ i ] - mm[ i ] ) / ( 2 * eps ), double( yp[ ev.op.pad( a, b, c ) ] ), ev.mass[ i ], ev.vol[ i ], double( ev.op.dia[ ev.op.pad( a, b, c ) ] ) );
        }
        // ( the histogram of the gaps )
        int hist[ 8 ] = {};
        for( int a = 0; a < ev.g.n[ 0 ]; ++a ) for( int b = 0; b < ev.g.n[ 1 ]; ++b ) for( int c = 0; c < ev.g.n[ 2 ]; ++c ) {
            const SI q = ev.g.idx( a, b, c );
            const double fd = ( mp[ q ] - mm[ q ] ) / ( 2 * eps ), hd = yp[ ev.op.pad( a, b, c ) ];
            const double e = std::abs( fd - hd ) / ( std::abs( fd ) + std::abs( hd ) + 1e-300 );
            hist[ std::clamp( int( std::floor( -std::log10( e + 1e-300 ) ) ), 0, 7 ) ]++;
        }
        std::printf( "    gaps by decade ( >= 1, 1e-1, .. 1e-7 ): %d %d %d %d %d %d %d %d\n", hist[ 0 ], hist[ 1 ], hist[ 2 ], hist[ 3 ], hist[ 4 ], hist[ 5 ], hist[ 6 ], hist[ 7 ] );
        {
            SI nb_b = 0, nb_i = 0, big_b = 0, big_i = 0, clip_big = 0;
            for( int a = 0; a < ev.g.n[ 0 ]; ++a ) for( int b = 0; b < ev.g.n[ 1 ]; ++b ) for( int c = 0; c < ev.g.n[ 2 ]; ++c ) {
                const SI q = ev.g.idx( a, b, c );
                const bool border = a == 0 || b == 0 || c == 0 || a == ev.g.n[ 0 ] - 1 || b == ev.g.n[ 1 ] - 1 || c == ev.g.n[ 2 ] - 1;
                const double fd = ( mp[ q ] - mm[ q ] ) / ( 2 * eps ), hd = yp[ ev.op.pad( a, b, c ) ];
                const bool big = std::abs( fd - hd ) / ( std::abs( fd ) + std::abs( hd ) + 1e-300 ) > 1e-4;
                ( border ? nb_b : nb_i ) += 1; ( border ? big_b : big_i ) += big;
                // ( a cell the octants refused: a mixed plane )
                double H[ 27 ], wlo[ 3 ], whi[ 3 ];
                ev.offsets( psi, a, b, c, H ); ev.walls( a, b, c, wlo, whi );
                Cell3Out o;
                clip_big += big && ! octant_cell( H, wlo, whi, o );
            }
            std::printf( "    gaps > 1e-4: %lld of %lld cells of the border, %lld of %lld inside; %lld of them refused by the octants\n",
                         ( long long ) big_b, ( long long ) nb_b, ( long long ) big_i, ( long long ) nb_i, ( long long ) clip_big );
        }
        ev.eval( psi, true );
    }
    GridStep step;
    for( int it = 0; ; ++it ) {
        st.residual = rel;
        if( rel <= tol_rel || ab <= tol_abs ) { st.status = 1; return; }
        if( it >= o.max_iter || n == 1 ) { st.status = n == 1 ? 1 : 2; return; }
        const double tl = now_ms();
        // ( the linear solver: the tents ( default ), Jacobi, or the multigrid of `Linear.h` on the same operator )
        Op3 &op = ev.op;
        std::vector<T> bp( op.PP, T( 0 ) ), xp;
        for( int a = 0; a < ev.g.n[ 0 ]; ++a ) for( int bb = 0; bb < ev.g.n[ 1 ]; ++bb ) for( int c = 0; c < ev.g.n[ 2 ]; ++c ) bp[ op.pad( a, bb, c ) ] = T( rv[ ev.g.idx( a, bb, c ) ] );
        int lit = 0;
        if( lin == 2 ) {
            std::vector<sdotplan::Facet> fac;
            if( ev.rowfac.empty() ) op.facets( fac );
            sdotplan::Laplacian L;
            L.assemble( n, ev.rowfac.empty() ? fac : ev.rowfac );
            if( ! solver->solves( L, rv, d ) ) { st.status = 4; return; }
        } else {
            if( lin == 0 ) {
                const double tb = now_ms();
                tents.build( op );
                t_build += now_ms() - tb;
                lit = pcg3( op, [&]( const auto &r, auto &z ) { tents( op, r, z ); }, bp, xp, T( o.cg_rtol ), 2000 );
            } else
                lit = pcg3( op, [&]( const auto &r, auto &z ) { for( SI q = 0; q < op.PP; ++q ) z[ q ] = op.dia[ q ] > 0 ? r[ q ] / op.dia[ q ] : T( 0 ); }, bp, xp, T( o.cg_rtol ), 20000 );
            for( int a = 0; a < ev.g.n[ 0 ]; ++a ) for( int bb = 0; bb < ev.g.n[ 1 ]; ++bb ) for( int c = 0; c < ev.g.n[ 2 ]; ++c ) d[ ev.g.idx( a, bb, c ) ] = xp[ op.pad( a, bb, c ) ];
            const double d0 = d[ 0 ];
            for( SI i = 0; i < n; ++i ) d[ i ] -= d0;
        }
        if( std::getenv( "SDOT_GRID3_DBG" ) && lin != 2 ) {
            // ( the residual of the solve, by the operator; and against the multigrid )
            std::vector<T> yp( op.PP, T( 0 ) ), dp( op.PP, T( 0 ) );
            for( int a = 0; a < ev.g.n[ 0 ]; ++a ) for( int bb = 0; bb < ev.g.n[ 1 ]; ++bb ) for( int c = 0; c < ev.g.n[ 2 ]; ++c ) dp[ op.pad( a, bb, c ) ] = T( d[ ev.g.idx( a, bb, c ) ] );
            op.apply( dp.data(), yp.data() );
            double e = 0, nb = 0;
            for( int a = 0; a < ev.g.n[ 0 ]; ++a ) for( int bb = 0; bb < ev.g.n[ 1 ]; ++bb ) for( int c = 0; c < ev.g.n[ 2 ]; ++c ) { const SI q = op.pad( a, bb, c ); e += ( yp[ q ] - bp[ q ] ) * ( yp[ q ] - bp[ q ] ); nb += bp[ q ] * bp[ q ]; }
            std::vector<sdotplan::Facet> fac;
            op.facets( fac );
            double e2 = 0;
            std::vector<double> y2( n, 0.0 );
            for( auto &f : fac ) y2[ f.i ] += f.c * ( d[ f.i ] - d[ f.j ] );
            for( SI i = 0; i < n; ++i ) e2 += ( y2[ i ] - rv[ i ] ) * ( y2[ i ] - rv[ i ] );
            SI nz = 0, nneg = 0; double vmin = 0, mmin = 1e300;
            for( int a = 0; a < ev.g.n[ 0 ]; ++a ) for( int bb = 0; bb < ev.g.n[ 1 ]; ++bb ) for( int c = 0; c < ev.g.n[ 2 ]; ++c ) { const SI q = op.pad( a, bb, c ); nz += op.dia[ q ] <= 0; for( int k = 0; k < 13; ++k ) { nneg += op.w[ k * op.PP + q ] < 0; vmin = std::min( vmin, double( op.w[ k * op.PP + q ] ) ); } mmin = std::min( mmin, ev.mass[ ev.g.idx( a, bb, c ) ] ); }
            for( auto &x : op.extras ) { nneg += x.w < 0; vmin = std::min( vmin, double( x.w ) ); }
            std::printf( "    lin it %d: |H d - b| / |b| %.3e by the operator, %.3e by the facets ( %d iterations ); ring %d, %zu extras, dia <= 0: %lld, negative weights %lld ( min %.3e ), min volume %.3e\n",
                         it, std::sqrt( e / nb ), std::sqrt( e2 / nb ), lit, ev.ring, op.extras.size(), ( long long ) nz, ( long long ) nneg, vmin, mmin );
        }
        st.lin_nb_iter += lit;
        if( std::getenv( "SDOT_SOLVE_TRACE" ) && lin == 0 && it == 0 && n > 100000 ) std::printf( "    ( tents build %.0f ms so far )\n", t_build );
        st.t_lin += ( now_ms() - tl ) / 1e3;
        // THE STEP ( `GridSteps.h::GridStep`, no `alpha*` here: OPTIMAL is SEARCH ): a refused trial proposes the next one, from where
        // the cells it left under the floor cross it ( `sdotplan::floor_crossing_or_half`: their masses at 0 and at `tau`, the slope `H d` ) and
        // the dual's secant; TRIALS halves ( the 3D solver until 2026-12-01: `tau = 1` each iteration )
        step.kind = o.step;
        const bool searching = step.kind != sdotplan::STEP_TRIALS;
        std::vector<double> m0, hd;
        double g0 = 0;
        if( searching ) {
            m0 = ev.mass;
            std::vector<T> dp( op.PP, T( 0 ) ), yp( op.PP, T( 0 ) );
            for( int a = 0; a < ev.g.n[ 0 ]; ++a ) for( int bb = 0; bb < ev.g.n[ 1 ]; ++bb ) for( int c = 0; c < ev.g.n[ 2 ]; ++c ) dp[ op.pad( a, bb, c ) ] = T( d[ ev.g.idx( a, bb, c ) ] );
            op.apply( dp.data(), yp.data() );
            hd.resize( n );
            for( int a = 0; a < ev.g.n[ 0 ]; ++a ) for( int bb = 0; bb < ev.g.n[ 1 ]; ++bb ) for( int c = 0; c < ev.g.n[ 2 ]; ++c ) hd[ ev.g.idx( a, bb, c ) ] = double( yp[ op.pad( a, bb, c ) ] );
            for( SI i = 0; i < n; ++i ) g0 += rv[ i ] * d[ i ];
        }
        double tau = searching ? step.first.first() : 1.0;
        bool ok = false;
        // ( near the solution a step that does not decrease the residual meets the noise of the integrals: a few refusals, not forty --
        // each costs an evaluation )
        const int max_halvings = rel < 1e-4 ? 4 : 40;
        for( int k = 0; k < max_halvings; ++k ) {
            for( SI i = 0; i < n; ++i ) trial[ i ] = psi[ i ] + tau * d[ i ];
            const double td = now_ms();
            const bool cert = ev.eval( trial, true );
            st.t_diag += ( now_ms() - td ) / 1e3; ++st.nb_diag;
            if( ! cert ) { ++st.nb_backtracks; tau /= 2; continue; }
            double r2, a2, l22;
            res( r2, a2, l22 );
            const double mm = *std::min_element( ev.mass.begin(), ev.mass.end() );
            if( mm >= eps0 && l22 <= ( 1 - tau / 2 ) * l2 ) { psi.swap( trial ); rel = r2; ab = a2; l2 = l22; ok = true; break; }
            ++st.nb_backtracks;
            double t_floor = 1e300, g1 = 0;
            if( searching ) {
                if( mm < eps0 )
                    for( SI i = 0; i < n; ++i ) if( ev.mass[ i ] < eps0 ) t_floor = std::min( t_floor, sdotplan::floor_crossing_or_half( m0[ i ], hd[ i ], ev.mass[ i ], tau, eps0 ) );
                for( SI i = 0; i < n; ++i ) g1 += rv[ i ] * d[ i ];
            }
            tau = step.next( tau, t_floor, g0, g1 );
        }
        if( ok && searching ) step.first.accepted( tau );
        ++st.nb_iter;
        if( dbg_newton ) {
            SI im = 0;
            for( SI i = 0; i < n; ++i ) if( std::abs( rv[ i ] ) / target[ i ] > std::abs( rv[ im ] ) / target[ im ] ) im = i;
            const Dims3 &g = ev.g;
            std::printf( "    newton %d: rel %.3e l2 %.3e, tau %.3e, %s, %d CG; worst cell ( %lld, %lld, %lld ): residual %.3e, target %.3e, volume %.3e\n", it, rel, l2, tau, ok ? "ok" : "FAILED", lit,
                         ( long long )( im / g.n[ 2 ] / g.n[ 1 ] ), ( long long )( im / g.n[ 2 ] % g.n[ 1 ] ), ( long long )( im % g.n[ 2 ] ), rv[ im ], target[ im ], ev.vol[ im ] );
        }
        if( ! ok ) { ev.eval( psi, true ); st.status = 3; return; }
    }
}

/// THE SOLVE: Na x Nb x Nc diracs of masses `nu` ( summing to 1 ), the grid's corner at `o3`, cells of side `h`, the uniform density on the
/// box. Outputs as `GridNewton2D.h::solve`: `weights` ( physical, gauge psi_0 = 0 ), `masses` ( fractions of the box ), `bary` ( 3 per
/// cell, physical ), `cost`
template<class MakeInteg>
Stats solve3( const CpuQueue &queue, const int *N, const double *o3, double h, MakeInteg &&make_integ /* ( const int *n, double hl, double volume ) */,
              const double *nu, const double *w0, const Options &o, double *weights, double *masses, double *bary, double &cost ) {
    using Integ = std::decay_t<decltype( make_integ( N, h, 1.0 ) )>;
    const double t0 = now_ms();
    Stats st;
    const Par par( queue );
    // the levels
    std::vector<Dims3> lv{ Dims3::level( N, 0 ) };
    const int stop = std::max( o.n0, 8 );
    if( ! w0 )
        while( std::max( { lv.back().n[ 0 ], lv.back().n[ 1 ], lv.back().n[ 2 ] } ) > stop ) lv.push_back( Dims3::level( N, int( lv.size() ) ) );
    // the masses of each level: block sums 2 x 2 x 2
    std::vector<std::vector<double>> nus( lv.size() );
    nus[ 0 ].assign( nu, nu + lv[ 0 ].size() );
    for( size_t l = 1; l < lv.size(); ++l ) {
        const Dims3 &f = lv[ l - 1 ], &c = lv[ l ];
        nus[ l ].assign( c.size(), 0.0 );
        for( int a = 0; a < f.n[ 0 ]; ++a ) for( int b = 0; b < f.n[ 1 ]; ++b ) for( int cc = 0; cc < f.n[ 2 ]; ++cc )
            nus[ l ][ c.idx( a / 2, b / 2, cc / 2 ) ] += nus[ l - 1 ][ f.idx( a, b, cc ) ];
    }
    const int lc = int( lv.size() ) - 1;
    std::vector<double> psi;
    if( w0 ) { psi.resize( lv[ 0 ].size() ); for( SI i = 0; i < lv[ 0 ].size(); ++i ) psi[ i ] = w0[ i ] / ( h * h ); }
    else psi.assign( lv[ lc ].size(), 0.0 );
    // THE WIDTH CONTINUATION ( gaussians, no start given ), as `GridNewton2D.h`: on the coarsest level, the density blurred by a gaussian of
    // width `b`, from half the box down by halves to a quarter of the smallest width, then the level loop with the density itself -- the far
    // tails would otherwise give Newton cells of almost no mass, and steps of 1e-5
    if constexpr ( requires( Integ &ig ) { ig.set_blur( 0.0 ); ig.smallest_sigma(); requires Integ::blurrable; } ) {
        if( ! w0 ) {
            const Dims3 gc = lv[ lc ];
            const double hl = std::ldexp( h, lc ), vol_phys = double( N[ 0 ] ) * N[ 1 ] * N[ 2 ] * h * h * h;
            Eval3<Integ> ev( gc, par, make_integ( gc.n, hl, vol_phys ) );
            const double side = h * std::max( { N[ 0 ], N[ 1 ], N[ 2 ] } ), smin = ev.integ[ 0 ].smallest_sigma(), S = gc.volume();
            std::vector<double> target( gc.size() );
            for( SI i = 0; i < gc.size(); ++i ) target[ i ] = nus[ lc ][ i ] * S;
            for( double b = side / 2; b > smin / 4; b /= 2 ) {
                for( Integ &ig : ev.integ ) ig.set_blur( b );
                Stats sl;
                newton3( ev, target, psi, std::max( o.tol_rel, o.ctol ), 0.0, o, sl );
                st.nb_iter += sl.nb_iter; st.nb_diag += sl.nb_diag; st.nb_backtracks += sl.nb_backtracks; st.lin_nb_iter += sl.lin_nb_iter;
                st.t_diag += sl.t_diag; st.t_lin += sl.t_lin; ++st.nb_levels;
                if( st.residual0 < 0 ) st.residual0 = sl.residual0;
                if( std::getenv( "SDOT_SOLVE_TRACE" ) ) std::printf( "  continuation b %.4e on %d^3: status %d, Newton %d, backtracks %d\n", b, gc.n[ 0 ], sl.status, sl.nb_iter, sl.nb_backtracks );
            }
        }
    }
    for( int l = lc; l >= 0; --l ) {
        const Dims3 g = lv[ l ];
        if( l < lc ) psi = refine_psi3( lv[ l + 1 ].n, psi, g.n );
        const double S = g.volume();
        std::vector<double> target( g.size() );
        for( SI i = 0; i < g.size(); ++i ) target[ i ] = nus[ l ][ i ] * S;
        const double hl = std::ldexp( h, l ), vol_phys = double( N[ 0 ] ) * N[ 1 ] * N[ 2 ] * h * h * h;
        Eval3<Integ> ev( g, par, make_integ( g.n, hl, vol_phys ) );
        Stats sl;
        const bool fine = l == 0;
        const double tlev = now_ms();
        newton3( ev, target, psi, fine ? o.tol_rel : std::max( o.tol_rel, o.ctol ), fine ? o.tol_abs * S : 0.0, o, sl );
        st.nb_iter += sl.nb_iter; st.nb_diag += sl.nb_diag; st.nb_backtracks += sl.nb_backtracks; st.lin_nb_iter += sl.lin_nb_iter;
        st.t_diag += sl.t_diag; st.t_lin += sl.t_lin; ++st.nb_levels;
        if( st.residual0 < 0 ) st.residual0 = sl.residual0;
        if( std::getenv( "SDOT_SOLVE_TRACE" ) && l == lc ) std::printf( "  ( %d threads )\n", par.nt );
        if constexpr ( ! Eval3<Integ>::unit ) if( std::getenv( "SDOT_SOLVE_TRACE" ) ) {
            ev.integ.clear();                            // ( their times go to the totals )
            std::printf( "  sdot cells so far ( thread seconds ): construction %.2f, integrals %.2f ( the mass alone %.2f )\n", t_make_total.load(), t_integ_total.load(), t_mass_total.load() );
        }
        if( std::getenv( "SDOT_SOLVE_TRACE" ) ) std::printf( "  level time %.0f ms ( newton3 )\n", now_ms() - tlev );
        if( std::getenv( "SDOT_SOLVE_TRACE" ) ) { std::printf( "  ( pcg: matvec %.0f ms, preconditioner %.0f ms )\n", pcg3_t[ 0 ], pcg3_t[ 1 ] ); pcg3_t[ 0 ] = pcg3_t[ 1 ] = 0; }
        if( std::getenv( "SDOT_SOLVE_TRACE" ) )
            std::printf( "  level %d x %d x %d: status %d, Newton %d, backtracks %d, residual %.3e; %lld evaluations ( %lld failed ring 1 ), cells by the octants %.2f %%, "
                         "clipped at ring 1 %.2f %%, at rings > 1 %lld; geometry %.3f s ( %.0f ns / cell ), linear %.3f s ( %d CG )\n", g.n[ 0 ], g.n[ 1 ], g.n[ 2 ],
                         sl.status, sl.nb_iter, sl.nb_backtracks, sl.residual, ( long long ) ev.c_evals, ( long long ) ev.c_failed1,
                         100.0 * ev.c_formula / std::max<SI>( 1, ev.c_formula + ev.c_clip1 ), 100.0 * ev.c_clip1 / std::max<SI>( 1, ev.c_formula + ev.c_clip1 ),
                         ( long long ) ev.c_ring, ev.c_ms / 1e3, 1e6 * ev.c_ms / std::max<double>( 1, double( ev.c_evals ) * g.size() ), sl.t_lin, sl.lin_nb_iter );
        if( ! fine ) continue;
        st.status = sl.status;
        st.residual = sl.residual;
        st.domain_mass = 1;
        // the outputs, physical: the moments by clipping at the ring that passed
        const SI n = g.size();
        const double tmo = now_ms();
        struct Tm { double t0; ~Tm() { if( std::getenv( "SDOT_SOLVE_TRACE" ) ) std::printf( "  moments %.0f ms\n", now_ms() - t0 ); } } tm{ tmo };
        cost = par.template sum<double>( g.n[ 0 ], n * 30, [&]( int a0, int a1 ) {
            const double ts0 = now_ms();
            struct Ts { int a0, a1; double t0; ~Ts() { if( std::getenv( "SDOT_GRID3_SLICES" ) ) std::printf( "    slice %d-%d: start %.2f ms, %.2f ms\n", a0, a1, t0, now_ms() - t0 ); } } ts{ a0, a1, ts0 };
            typename Eval3<Integ>::Scratch sc;
            Integ ig_local = ev.integ[ 0 ], *ig_m = &ig_local;   // ( the density's own copy for this slice )
            if constexpr ( ! Eval3<Integ>::unit ) ig_local.bind( psi.data() );
            ( void ) ig_m;
            static const bool dbg_cells = std::getenv( "SDOT_GRID3_DBG" );   // ( getenv takes a lock: never per cell )
            double cst = 0, wlo[ 3 ], whi[ 3 ];
            for( int a = a0; a < a1; ++a ) for( int b = 0; b < g.n[ 1 ]; ++b ) for( int c = 0; c < g.n[ 2 ]; ++c ) {
                const SI i = g.idx( a, b, c );
                ev.walls( a, b, c, wlo, whi );
                ev.ring_planes( psi, a, b, c, ev.lv[ i ], sc.e, sc.h, sc.j );
                const int ne = int( sc.j.size() );
                sc.id.assign( ne, -1 );
                bool empty;
                double v = 0, mx[ 3 ] = { 0, 0, 0 }, m2 = 0;
                static const int dbg_mode = std::getenv( "SDOT_GRID3_MOM" ) ? std::atoi( std::getenv( "SDOT_GRID3_MOM" ) ) : 0;   // ( TEMPORARY: 1 no moments, 2 no clip )
                if constexpr ( ! Eval3<Integ>::unit ) {
                    // ( the density: sdot's cell from the same neighbours; `v` its mass )
                    std::vector<int> ranks( sc.j.begin(), sc.j.end() );
                    double bxs[ 3 ] = { 0, 0, 0 };
                    if( ! ig_m->moments( i, ranks.data(), int( ranks.size() ), v, bxs, m2 ) ) v = std::numeric_limits<double>::quiet_NaN();
                    for( int d = 0; d < 3; ++d ) mx[ d ] = bxs[ d ] * v;
                } else
                if( dbg_mode == 2 ) v = ev.vol[ i ];
                else if( ! build_clip( sc.cl, wlo, whi, ne, sc.e.data(), sc.h.data(), sc.id.data(), empty ) ) v = std::numeric_limits<double>::quiet_NaN();
                else if( ! empty && dbg_mode == 0 ) cell3_moments( sc.cl, v, mx, m2 );
                else if( ! empty ) v = ev.vol[ i ];
                if( Eval3<Integ>::unit && dbg_cells && std::abs( v - ev.vol[ i ] ) > 1e-12 )
                {
                    std::printf( "  cell %d %d %d: moments %.6f, eval %.6f, measure %.6f\n  H", a, b, c, v, ev.vol[ i ], sc.cl.measure() );
                    for( int q = 0; q < ne && q < 26; ++q ) std::printf( " %d,%d,%d:%.17g", sc.e[ 3 * q ], sc.e[ 3 * q + 1 ], sc.e[ 3 * q + 2 ], sc.h[ q ] );
                    std::printf( "\n  W %.17g %.17g %.17g %.17g %.17g %.17g\n", wlo[ 0 ], wlo[ 1 ], wlo[ 2 ], whi[ 0 ], whi[ 1 ], whi[ 2 ] );
                }
                weights[ i ] = h * h * ( psi[ i ] - psi[ 0 ] );
                masses[ i ] = v / S;
                const int p[ 3 ] = { a, b, c };
                for( int d = 0; d < 3; ++d ) bary[ 3 * i + d ] = o3[ d ] + h * ( p[ d ] + 0.5 + ( v > 0 ? mx[ d ] / v : 0.0 ) );
                cst += h * h * m2 / S;
            }
            return cst;
        } );
    }
    st.t_total = ( now_ms() - t0 ) / 1e3;
    return st;
}

} // namespace grid
} // namespace sdot
