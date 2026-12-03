#pragma once

// =====================================================================================
// THE SWEEPS OF A 3D SOLVE FROM THE GRAPH OF THE PREVIOUS DIAGRAM, as `Rings2D.h` ( `Sweep.h`, the default: `SDOT_RINGS=0` turns them off ).
//
// Kept from a sweep to the next: the connectivity of the hessian ( 32 bits ), the weights, a margin per cell. Nothing of the geometry. A cell is cut by its
// neighbours in the graph ( `Cell3.h` ), tested against theirs ( the support test, 2 hops ), then measured.
//
// THE PROOF is in the zones ( `Zones3D.h` ): the volumes add up, or not. Facets prove nothing. Each cell of a zone in excess is made again ONCE, by the
// seeds of the zones whose box meets it ( `by_zones` ), which is exact: every cell of the pass contains the true one and lies in the box of its zone, so
// a seed whose zone box misses the cell cannot cut it, and every other one is applied. No rounds, nothing judged again. Any density, any bounded convex
// domain, any group of isometries.
//
// THE WALKS wait for the tree's majorants as in `Rings2D.h`: put off ( `Th::later` ) while `walk_ready` is false, made at the end of
// their pass after one `prep()` ( `walk_later` ).
// =====================================================================================

#include "../ZoneCertificate.h"
#include "Images.h"
#include "Zones3D.h"
#include "Extents.h"
#include <cstdlib>
#include "Laplacian.h"
#include "RingsMem.h"
#include <loom/support/kernels/CpuQueue.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <thread>
#include <vector>

namespace sdot {
namespace sdotplan {

template<bool PER>
struct Rings3D {
    static constexpr double PC = 16, PER_ZONE = 512;
    struct alignas( 128 ) Th {
        Cell3 c, d;
        typename Zones3D<PER>::Th zt;
        std::vector<int> ids, cand;
        std::vector<double> cs, cx, cy, cz, cr, ch;
        std::vector<std::pair<double,int>> hit;
        std::vector<SI> doubt;
        std::vector<SI> late;
        typename Extents<3,PER>::Stats xs;
        std::vector<int> sv;
        std::vector<double> vx, vy, vz, vol;
        long long n_full = 0;
        double t_redo = 0;
        long long n_redo = 0, n_xfail = 0;
        long long n_skip = 0, n_early = 0, n_fail = 0, n_thin = 0;
        bool overflow = false;
        std::vector<std::pair<SI,bool>> later;           ///< the walks put off ( `walk_ready` ), with their `deposit`
    };
    struct Rec { SI beg = 0; int th = 0, cnt = 0; };

    SI n = 0;
    int nt = 1, trace = 0;
    Images<3,PER> img;
    Cell3 base;                                          ///< the start cell, its walls named `-1 - w`
    std::vector<int> wall_ids;
    std::vector<double> wall_planes;
    Zones3D<PER> zones;
    bool have_tree = false;                              ///< ( the boxes of this sweep are all there )
    bool flat = false, have = false, ready = false, keep = false, zones_ready = false;
    bool walk_ready = true;                              ///< the tree's majorants are those of the weights: a walk can run now
    double rho = 1, rho_max = 0, floor = 0;
    bool rejected = false;
    std::vector<double> A, Wp;
    std::vector<float> slack, slackp, mdw;
    std::vector<int> off, nb;
    std::vector<unsigned char> lvl, lvlp, flag, forced, bad;
    std::vector<double> exc;
    std::vector<Rec> rec;
    std::vector<Th> th;
    int ext_mode = [] { const char *e = std::getenv( "SDOT_RINGS_EXT" ); return e ? std::atoi( e ) : 7; }();   ///< default 7. 0: the walk; 1: the extents, 2: those of the groups only; 4: every cell, no support test, no zones; 7: the boxes of the zones ( `by_zones` )
    bool cell_boxes() const { return ext_mode && ext_mode < 7; }
    double per_zone = [] { const char *e = std::getenv( "SDOT_RINGS_PZ" ); return e ? std::atof( e ) : PER_ZONE; }();
    int zone_mode = [] { const char *e = std::getenv( "SDOT_RINGS_ZONES" ); return e ? std::atoi( e ) : 4; }();   ///< default 4. the boxes of the zones ( `ZoneTree.h` ): 0 here, others in `sweep`; 4: the grid, then the cells ( 3 ) once a zone is crowded
    std::vector<float> MX, MY, MZ;                       ///< the middles of the cells ( `zone_mode` 3 )
    double t_zones = 0;
    int zone_sweeps = 0;                                 ///< sweeps since the zones were made ( `zone_mode` 3: made again at 1, 2, 3, 4, 6, 8, 12, 16, 24... )
    static bool remake( int s ) { static const bool every = [] { const char *e = std::getenv( "SDOT_RINGS_ZEVERY" ); return e && std::atoi( e ); }(); if ( every || s <= 4 ) return true; int p = 1; while ( p * 4 <= s ) p *= 2; return s == 2 * p || s == 3 * p; }
    std::vector<double> zbox;                            ///< the box of the cells of each zone
    std::vector<int> zoff, zids;                         ///< the cells of each zone
    std::vector<double> zsx, zsy, zsz, zsw;              ///< their seeds ( images ) and weights, as `zids`, zone by zone when first needed ( `gather` )
    std::vector<unsigned char> zst;                      ///< per zone: 0 not filled, 1 being filled, 2 filled
    double hull[ 6 ];
    bool only_walk = false;
    static constexpr int ZR = 16;
    std::vector<double> rbox;                            ///< the box of `ZR` zones in a row
    Extents<3,PER> ext;
    std::vector<int> pre;                                ///< the planes of the cells to be made again, before
    std::vector<SI> pre_off;

    void set_box( SI i, const Cell3 &c, const double *p ) {
        if ( c.fail ) { ext.set( i, base_lo, base_hi ); return; }
        if ( c.nv == 0 ) { ext.set_empty( i ); return; }
        double lo[ 3 ], hi[ 3 ];
        box_of( c, p, lo, hi );
        ext.set( i, lo, hi );
    }
    double base_lo[ 3 ], base_hi[ 3 ];
    static void box_of( const Cell3 &c, const double *p, double *lo, double *hi ) {
        double a[ 6 ] = { c.x[ 0 ], c.x[ 0 ], c.y[ 0 ], c.y[ 0 ], c.z[ 0 ], c.z[ 0 ] };
        for ( int v = 1; v < c.nv; ++v ) {
            a[ 0 ] = std::min( a[ 0 ], c.x[ v ] ); a[ 1 ] = std::max( a[ 1 ], c.x[ v ] ); a[ 2 ] = std::min( a[ 2 ], c.y[ v ] ); a[ 3 ] = std::max( a[ 3 ], c.y[ v ] );
            a[ 4 ] = std::min( a[ 4 ], c.z[ v ] ); a[ 5 ] = std::max( a[ 5 ], c.z[ v ] );
        }
        for ( int d = 0; d < 3; ++d ) { const double e = 1e-13 * ( std::fabs( p[ d ] ) + a[ 2 * d + 1 ] - a[ 2 * d ] ); lo[ d ] = p[ d ] + a[ 2 * d ] - e; hi[ d ] = p[ d ] + a[ 2 * d + 1 ] + e; }
    }

    static double clk() { return std::chrono::duration<double>( std::chrono::steady_clock::now().time_since_epoch() ).count(); }

    /// the walls of the loaded domain `c`; `false`: not a case for this
    template<class Local,class Pos> bool setup( const Local &c, SI n_, int nt_, Pos &&pos ) {
        if ( c.unbounded ) return false;
        std::vector<int> ids;
        std::vector<double> pl;
        for ( int k = 0; k < c.nc; ++k ) {
            double dir[ 3 ], of;
            if ( c.cid[ k ] >= 0 || ! c.plane_of_cut( k, dir, of ) ) return false;
            const double l = 1 / std::sqrt( dir[ 0 ] * dir[ 0 ] + dir[ 1 ] * dir[ 1 ] + dir[ 2 ] * dir[ 2 ] );
            ids.push_back( c.cid[ k ] );
            for ( int d = 0; d < 3; ++d ) pl.push_back( dir[ d ] * l );
            pl.push_back( of * l );
        }
        if ( n == n_ && ids == wall_ids && pl == wall_planes ) return ready;
        n = n_; nt = nt_; wall_ids = ids; wall_planes = pl;
        ready = have = zones_ready = false;
        double lo[ 3 ] = { 1e300, 1e300, 1e300 }, hi[ 3 ] = { -1e300, -1e300, -1e300 }, g[ 3 ] = { 0, 0, 0 };
        for ( int v = 0; v < c.nv; ++v ) for ( int d = 0; d < 3; ++d ) { lo[ d ] = std::min( lo[ d ], double( c.v[ d ][ v ] ) ); hi[ d ] = std::max( hi[ d ], double( c.v[ d ][ v ] ) ); g[ d ] += c.v[ d ][ v ] / c.nv; }
        for ( int d = 0; d < 3; ++d ) { const double e = hi[ d ] - lo[ d ]; lo[ d ] -= e; hi[ d ] += e; }
        base.box( lo, hi );
        for ( int w = 0; w < int( ids.size() ); ++w ) {
            double *p = &wall_planes[ 4 * w ];
            if ( p[ 0 ] * g[ 0 ] + p[ 1 ] * g[ 1 ] + p[ 2 ] * g[ 2 ] > p[ 3 ] ) return false;
            base.cut( p[ 0 ], p[ 1 ], p[ 2 ], p[ 3 ], -101 - w );
        }
        base.compact();
        if ( base.fail || base.nv < 4 ) return false;
        for ( int k = 0; k < base.np; ++k ) { if ( base.id[ k ] > -101 ) return false; base.id[ k ] += 100; }
        { const double o[ 3 ] = { 0, 0, 0 }; box_of( base, o, base_lo, base_hi ); }
        A.resize( n ); slack.resize( n ); lvl.resize( n ); flag.resize( n ); rec.resize( n ); mdw.resize( n ); forced.assign( n, 0 );
        if ( int( th.size() ) != nt ) th = std::vector<Th>( nt );
        return ready = true;
    }
    template<class Pos> void set_zones( Pos &&pos ) {
        if ( zones_ready || zone_mode ) return;   // ( the others need the density or the seeds: in `sweep` )
        zones.setup( n, img, base, per_zone, 0, 1, []( auto &&f ) { f( 0 ); }, []( int, const Cell3 & ) { return 0.0; }, []( long long, double * ) {} );
        bad.assign( zones.NZ, 0 ); exc.assign( zones.NZ, 0 );
        zones_ready = true;
    }
    double volume_of_domain() { Cell3 c; const double p[ 3 ] = { base.x[ 0 ], base.y[ 0 ], base.z[ 0 ] }; c.copy( base, p ); return c.measure(); }

    template<class P> static void pos_of( const P &pd, int id, double *p ) { const auto q = pd.point( id ); for ( int d = 0; d < 3; ++d ) p[ d ] = double( q[ d ] ); }

    /// the neighbours of the cell in `r`, the largest facets first ( the cell is small soon at the next sweep )
    void sort_rec( Th &t, const Rec &r ) const {
        int *a = t.ids.data() + r.beg;
        double *c = t.cs.data() + r.beg;
        for ( int i = 1; i < r.cnt; ++i ) {
            const int id = a[ i ]; const double v = c[ i ];
            int q = i;
            for ( ; q && c[ q - 1 ] < v; --q ) { c[ q ] = c[ q - 1 ]; a[ q ] = a[ q - 1 ]; }
            c[ q ] = v; a[ q ] = id;
        }
    }
    void put( Th &t, Rec &r, int j, double c ) const {
        for ( int q = 0; q < r.cnt; ++q ) if ( img.seed_of( t.ids[ r.beg + q ] ) == j ) { t.cs[ r.beg + q ] = c; return; }
        t.ids.push_back( j ); t.cs.push_back( c ); ++r.cnt;
    }
    /// the cell `i` cut by the `cnt` planes `ids`, in `c`
    template<class P> void build( Cell3 &c, const P &pd, SI i, const int *ids, int cnt ) const {
        double p[ 3 ], q[ 3 ];
        pos_of( pd, int( i ), p );
        const double wi = double( pd.weight( i ) );
        c.copy( base, p );
        for ( int k = 0; k < cnt; ++k ) {
            pos_of( pd, ids[ k ], q );
            const double a = q[ 0 ] - p[ 0 ], b = q[ 1 ] - p[ 1 ], e = q[ 2 ] - p[ 2 ], d2 = a * a + b * b + e * e;
            if ( d2 > 0 ) c.cut( a, b, e, ( d2 + ( wi - double( pd.weight( ids[ k ] ) ) ) ) / 2, ids[ k ] );
        }
    }
    /// `exact( tid, i, mass, facet, ids, nullptr )`: the walk
    template<class P,class Exact> bool by_walk( Th &t, int tid, const P &pd, SI i, Exact &&exact, bool deposit ) {
        if ( ! walk_ready ) { t.later.push_back( { i, deposit } ); return true; }
        Rec r{ SI( t.ids.size() ), tid, 0 };
        double mass = 0;
        const bool ok = exact( tid, i, mass, [&]( SI j, double c ) { put( t, r, int( j ), c ); }, [&]( int id ) { t.ids.push_back( id ); t.cs.push_back( 0 ); ++r.cnt; }, nullptr );
        if ( ! ok ) { t.overflow = true; return false; }
        sort_rec( t, r );
        A[ i ] = mass; rec[ i ] = r; lvl[ i ] = 4; slack[ i ] = -1;
        if ( deposit ) deposit_rec( t, pd, i );
        return true;
    }
    /// the cell as it is recorded, in the zones
    template<class P> void deposit_rec( Th &t, const P &pd, SI i ) {
        const int *pl = th[ rec[ i ].th ].ids.data() + rec[ i ].beg, cnt = rec[ i ].cnt;
        if ( cnt == 0 ) return;
        const bool first = ext_mode >= 7 && ! have_tree;
        build( t.d, pd, i, pl, cnt );
        double p[ 3 ]; pos_of( pd, int( i ), p );
        if ( cell_boxes() && ! have_tree ) set_box( i, t.d, p );
        if ( t.d.fail && first ) { const double o[ 3 ] = { 0, 0, 0 }; zones.grow( t.zt, i, 0, 0, o, base_lo, base_hi ); }
        if ( t.d.fail ) { t.zt.loose.push_back( i ); return; }
        if ( t.d.nv < 4 ) return;
        zones.put( t.zt, i, t.d, t.d.measure(), p );
    }

    template<class P,class Exact> void cell( Th &t, int tid, const P &pd, SI i, Exact &&exact ) {
        const int *ids = nb.data() + off[ i ], cnt = off[ i + 1 ] - off[ i ];
        if ( cell_boxes() && ! forced[ i ] && cnt < 4 ) { ++t.n_early; ext.set( i, base_lo, base_hi ); A[ i ] = 0; lvl[ i ] = 1; slack[ i ] = -1; rec[ i ] = Rec{ SI( t.ids.size() ), tid, 0 }; t.late.push_back( i ); return; }
        if ( cnt == 0 || forced[ i ] ) { ++t.n_early; by_walk( t, tid, pd, i, exact, true ); return; }   // ( a corner cell has three neighbours: no walk, the zones prove it as any other )
        Cell3 &c = t.c;
        double p[ 3 ]; pos_of( pd, int( i ), p );
        const double wi = double( pd.weight( i ) );
        build( c, pd, i, ids, cnt );
        slack[ i ] = -1; lvl[ i ] = 1;
        if ( ext_mode == 4 && ! c.fail ) {
            set_box( i, c, p );
            rec[ i ] = Rec{ SI( t.ids.size() ), tid, 0 }; A[ i ] = 0;
            if ( c.nv == 0 ) return;
            c.compact();
            for ( int q = 0; q < c.np; ++q ) if ( c.id[ q ] >= 0 ) { t.ids.push_back( c.id[ q ] ); t.cs.push_back( 0 ); ++rec[ i ].cnt; }
            t.late.push_back( i );
            return;
        }
        if ( ! c.fail && c.nv ) {
            if ( lvlp[ i ] < 2 && slackp[ i ] > PC * mdw[ i ] ) { slack[ i ] = float( slackp[ i ] - PC * mdw[ i ] ); ++t.n_skip; }
            else support( t, pd, i, p, wi );
        }
        if ( c.fail ) { ++t.n_fail; by_walk( t, tid, pd, i, exact, true ); return; }
        if ( cell_boxes() ) set_box( i, c, p );
        finish( t, tid, pd, i, exact, true );
    }
    /// the seeds of zone `z`, in `zsx... zsw` from `zoff[ z ]`: filled by the first thread that needs them, shared ( one copy, whatever the threads )
    template<class P> void gather( const P &pd, int z ) {
        std::atomic_ref<unsigned char> st( zst[ z ] );
        if ( st.load( std::memory_order_acquire ) == 2 ) return;
        unsigned char e = 0;
        if ( st.compare_exchange_strong( e, 1, std::memory_order_acq_rel ) ) {
            for ( int k = zoff[ z ]; k < zoff[ z + 1 ]; ++k ) { double q[ 3 ]; pos_of( pd, zids[ k ], q ); zsx[ k ] = q[ 0 ]; zsy[ k ] = q[ 1 ]; zsz[ k ] = q[ 2 ]; zsw[ k ] = double( pd.weight( zids[ k ] ) ); }
            st.store( 2, std::memory_order_release );
            return;
        }
        while ( st.load( std::memory_order_acquire ) != 2 ) std::this_thread::yield();
    }
    /// the cell made again, from the planes `pl`, by the cells of the zones whose box it meets: `C_j` is in the box of its zone, and two neighbours touch
    template<class P,class Exact> bool by_zones( Th &t, int tid, const P &pd, SI i, Exact &&exact, bool deposit, const int *pl, int cnt ) {
        Cell3 &c = t.c;
        double p[ 3 ]; pos_of( pd, int( i ), p );
        const double wi = double( pd.weight( i ) );
        bool walk = false;
        long long seen = 0;
        build( c, pd, i, pl, cnt );
        for ( int g = 0; g < img.nI && ! walk && ! c.fail && c.nv; ++g ) {
            double lo[ 3 ], hi[ 3 ], q[ 3 ], R2 = 0, RR = 0;
            auto refresh = [&] {                         // the cell in the image `g`
                t.vx.resize( c.nv ); t.vy.resize( c.nv ); t.vz.resize( c.nv );
                for ( int d = 0; d < 3; ++d ) { lo[ d ] = 1e300; hi[ d ] = -1e300; }
                for ( int v = 0; v < c.nv; ++v ) {
                    const double a[ 3 ] = { c.x[ v ], c.y[ v ], c.z[ v ] }; double b[ 3 ];
                    img.vec( g, a, b );
                    t.vx[ v ] = b[ 0 ]; t.vy[ v ] = b[ 1 ]; t.vz[ v ] = b[ 2 ];
                    for ( int d = 0; d < 3; ++d ) { lo[ d ] = std::min( lo[ d ], b[ d ] ); hi[ d ] = std::max( hi[ d ], b[ d ] ); }
                }
                for ( int d = 0; d < 3; ++d ) { const double e = 1e-13 * ( std::fabs( q[ d ] ) + hi[ d ] - lo[ d ] + zones.size ); lo[ d ] += q[ d ] - e; hi[ d ] += q[ d ] + e; }
                R2 = c.reach2() * ( 1 + 1e-12 ); RR = std::sqrt( R2 );
            };
            img.point( g, p, q );
            refresh();
            auto meets = [&]( const double *b ) { return ( b[ 0 ] <= hi[ 0 ] ) & ( b[ 1 ] <= hi[ 1 ] ) & ( b[ 2 ] <= hi[ 2 ] ) & ( b[ 3 ] >= lo[ 0 ] ) & ( b[ 4 ] >= lo[ 1 ] ) & ( b[ 5 ] >= lo[ 2 ] ); };
            if ( ! meets( hull ) ) continue;
            for ( int z = 0; z < zones.NZ && ! walk; ++z ) {
                if ( z % ZR == 0 ) { ++t.xs.nodes; if ( ! meets( &rbox[ 6 * size_t( z / ZR ) ] ) ) { z += ZR - 1; continue; } }
                ++t.xs.nodes;
                if ( ! meets( &zbox[ 6 * size_t( z ) ] ) ) continue;
                const int m = zoff[ z + 1 ] - zoff[ z ];
                ++t.xs.groups; t.xs.cells += m; seen += m;
                if ( seen > 40000 ) { ++t.n_full; walk = true; break; }
                gather( pd, z );
                const size_t zo = size_t( zoff[ z ] );
                const double *__restrict X = zsx.data() + zo, *__restrict Y = zsy.data() + zo, *__restrict Z = zsz.data() + zo, *__restrict W = zsw.data() + zo;
                // those whose plane meets the sphere of the cell, then the cell
                t.vol.resize( m ); t.sv.clear();
                double *__restrict k2 = t.vol.data();
                const double q0 = q[ 0 ], q1 = q[ 1 ], q2 = q[ 2 ], R4 = 4 * R2, l0 = lo[ 0 ] - q0, l1 = lo[ 1 ] - q1, l2 = lo[ 2 ] - q2, h0 = hi[ 0 ] - q0, h1 = hi[ 1 ] - q1, h2 = hi[ 2 ] - q2, pad = 1e-13 * zones.size * zones.size;
                #pragma GCC ivdep
                for ( int k = 0; k < m; ++k ) {
                    const double a = X[ k ] - q0, b = Y[ k ] - q1, e = Z[ k ] - q2, d2 = a * a + b * b + e * e, r0 = d2 + wi - W[ k ], rr = std::max( r0, 0. );
                    const double sup = std::max( a * l0, a * h0 ) + std::max( b * l1, b * h1 ) + std::max( e * l2, e * h2 );   // ( of the box of the cell )
                    k2[ k ] = std::min( R4 * d2 - rr * rr, 2 * sup - r0 + pad );
                }
                for ( int k = 0; k < m; ++k ) if ( k2[ k ] >= 0 ) t.sv.push_back( k );
                const int ns = int( t.sv.size() );
                t.cx.resize( ns ); t.cy.resize( ns ); t.cz.resize( ns ); t.cr.resize( ns ); t.ch.assign( ns, -1e300 );
                for ( int u = 0; u < ns; ++u ) { const int k = t.sv[ u ]; t.cx[ u ] = X[ k ] - q0; t.cy[ u ] = Y[ k ] - q1; t.cz[ u ] = Z[ k ] - q2; t.cr[ u ] = t.cx[ u ] * t.cx[ u ] + t.cy[ u ] * t.cy[ u ] + t.cz[ u ] * t.cz[ u ] + wi - W[ k ]; }
                double *__restrict h = t.ch.data();
                const double *__restrict x = t.cx.data(), *__restrict y = t.cy.data(), *__restrict zz = t.cz.data();
                for ( int v = 0; v < c.nv; ++v ) {
                    const double a = t.vx[ v ], b = t.vy[ v ], e = t.vz[ v ];
                    #pragma GCC ivdep
                    for ( int u = 0; u < ns; ++u ) { const double f = a * x[ u ] + b * y[ u ] + e * zz[ u ]; h[ u ] = f > h[ u ] ? f : h[ u ]; }
                }
                t.hit.clear();
                for ( int u = 0; u < ns; ++u ) {
                    const double d2 = x[ u ] * x[ u ] + y[ u ] * y[ u ] + zz[ u ] * zz[ u ], f = t.cr[ u ] - 2 * h[ u ];
                    if ( f < 1e-13 * ( d2 + std::fabs( t.cr[ u ] ) + zones.size * ( RR + std::sqrt( d2 ) ) ) ) t.hit.push_back( { f, t.sv[ u ] } );
                }
                std::sort( t.hit.begin(), t.hit.end() );
                bool any = false;
                for ( auto &b : t.hit ) {
                    const int id = g ? ( img.inv[ g ] < 0 ? -1 : img.through( img.inv[ g ], zids[ zoff[ z ] + b.second ] ) ) : zids[ zoff[ z ] + b.second ];
                    if ( id < 0 || id == i ) continue;
                    double e[ 3 ]; pos_of( pd, id, e );
                    for ( int d = 0; d < 3; ++d ) e[ d ] -= p[ d ];
                    const double d2 = e[ 0 ] * e[ 0 ] + e[ 1 ] * e[ 1 ] + e[ 2 ] * e[ 2 ];
                    if ( ! ( d2 > 0 ) ) { walk = true; break; }   // ( a seed at the same place: which one keeps the cell is the walk's rule )
                    bool there = false;
                    for ( int k = 0; k < c.np; ++k ) there |= c.id[ k ] == id;
                    if ( there ) continue;
                    if ( c.cut( e[ 0 ], e[ 1 ], e[ 2 ], ( d2 + wi - double( pd.weight( id ) ) ) / 2, id ) ) { any = true; ++t.xs.cuts; if ( c.np > Cell3::PM - 8 ) c.compact(); }
                    if ( c.fail || c.nv == 0 ) break;
                }
                if ( c.fail || c.nv == 0 ) break;
                if ( any ) refresh();
            }
        }
        if ( c.fail || walk ) { ++t.n_xfail; return by_walk( t, tid, pd, i, exact, deposit ); }
        lvl[ i ] = 5; slack[ i ] = -1;
        finish( t, tid, pd, i, exact, deposit );
        return ! t.overflow;
    }
    /// the cell made again by the extents, from the planes `pl`
    template<class P,class Exact> bool by_ext( Th &t, int tid, const P &pd, SI i, Exact &&exact, bool deposit, const int *pl, int cnt ) {
        const double t0 = clk();
        ++t.n_redo;
        bool res = true;
        if ( ext_mode >= 7 && ! forced[ i ] && ! only_walk )
            res = by_zones( t, tid, pd, i, exact, deposit, pl, cnt );
        else if ( ! cell_boxes() || forced[ i ] )
            res = by_walk( t, tid, pd, i, exact, deposit );
        else {
            Cell3 &c = t.c;
            double p[ 3 ], R2 = 0; pos_of( pd, int( i ), p );
            bool same = false;                           // ( a seed at the same place: which one keeps the cell is the walk's rule )
            const double wi = double( pd.weight( i ) );
            build( c, pd, i, pl, cnt );
            if ( ! c.fail && c.nv ) {
                R2 = c.reach2() * ( 1 + 1e-12 );
                ext.candidates( img, i, p, t.xs, [&]( double *lo, double *hi ) { if ( c.fail || c.nv == 0 ) return false; box_of( c, p, lo, hi ); return true; }, [&]( int id ) {
                    for ( int q = 0; q < c.np; ++q ) if ( c.id[ q ] == id ) return false;
                    double e[ 3 ]; pos_of( pd, id, e );
                    for ( int d = 0; d < 3; ++d ) e[ d ] -= p[ d ];
                    const double d2 = e[ 0 ] * e[ 0 ] + e[ 1 ] * e[ 1 ] + e[ 2 ] * e[ 2 ], rr = d2 + wi - double( pd.weight( id ) );
                    if ( ! ( d2 > 0 ) ) { same = true; return false; }
                    if ( ( rr > 0 && rr * rr >= 4 * R2 * d2 ) ) return false;
                    const bool a = c.cut( e[ 0 ], e[ 1 ], e[ 2 ], rr / 2, id );
                    if ( a ) { R2 = c.reach2() * ( 1 + 1e-12 ); if ( c.np > Cell3::PM - 8 ) c.compact(); }
                    return a;
                } );
            }
            if ( c.fail || same ) { ++t.n_xfail; res = by_walk( t, tid, pd, i, exact, deposit ); }
            else {
                lvl[ i ] = 4; slack[ i ] = -1;
                finish( t, tid, pd, i, exact, deposit );
                res = ! t.overflow;
            }
        }
        t.t_redo += clk() - t0;
        return res;
    }
    /// `t.c` is the cell `i`
    template<class P,class Exact> void finish( Th &t, int tid, const P &pd, SI i, Exact &&exact, bool deposit ) {
        Cell3 &c = t.c;
        double p[ 3 ]; pos_of( pd, int( i ), p );
        Rec r{ SI( t.ids.size() ), tid, 0 };
        if ( c.nv == 0 ) { A[ i ] = 0; rec[ i ] = r; return; }
        const double vol = c.measure();
        if ( deposit ) {
            zones.put( t.zt, i, c, vol, p );
            // a cell whose volume is within the rounding of the zones ( a sliver, or flat: 0 or less ) adds nothing they can see: the walk
            if ( have ) { const double r = std::sqrt( c.reach2() ) + zones.hs; if ( ! ( vol > 64 * 6e-16 * r * r * r ) ) { t.zt.loose.push_back( i ); ++t.n_thin; } }
        }
        double smax = 0;
        for ( int k = 0; k < c.np; ++k ) smax = std::max( smax, c.Sx[ k ] * c.Sx[ k ] + c.Sy[ k ] * c.Sy[ k ] + c.Sz[ k ] * c.Sz[ k ] );
        for ( int k = 0; k < c.np; ++k ) if ( c.id[ k ] >= 0 ) {
            const double s2 = c.Sx[ k ] * c.Sx[ k ] + c.Sy[ k ] * c.Sy[ k ] + c.Sz[ k ] * c.Sz[ k ];
            if ( ! ( s2 > 0 ) ) continue;
            if ( flat && ! ( s2 > 1e-28 * smax ) ) { t.ids.push_back( c.id[ k ] ); t.cs.push_back( 0 ); ++r.cnt; continue; }
            t.ids.push_back( c.id[ k ] ); ++r.cnt;
            t.cs.push_back( flat ? rho * std::sqrt( s2 / ( c.pa[ k ] * c.pa[ k ] + c.pb[ k ] * c.pb[ k ] + c.pc[ k ] * c.pc[ k ] ) ) / 4 : 0 );
        }
        double mass = rho * vol;
        if ( ! flat ) {
            mass = 0;
            if ( ! exact( tid, i, mass, [&]( SI j, double v ) { put( t, r, int( j ), v ); }, []( int ) {}, &c ) ) { t.overflow = true; return; }
        }
        sort_rec( t, r );
        A[ i ] = mass; rec[ i ] = r;
    }
    template<class P> void support( Th &t, const P &pd, SI i, const double *p, double wi ) {
        Cell3 &c = t.c;
        const double R2 = c.reach2() * ( 1 + 1e-12 ), RR = std::sqrt( R2 );
        t.cand.clear(); t.cx.clear(); t.cy.clear(); t.cz.clear(); t.cr.clear();
        // ( the candidates met twice: a small table of those seen )
        constexpr int H = 1024;
        static thread_local int key[ H ];
        static thread_local SI who[ H ];
        static thread_local SI stamp = 0;
        ++stamp;
        auto seen = [&]( int id ) {
            unsigned h = unsigned( id ) * 2654435761u >> 22;
            for ( int k = 0; k < 8; ++k, h = ( h + 1 ) & ( H - 1 ) ) {
                if ( who[ h ] != stamp ) { who[ h ] = stamp; key[ h ] = id; return false; }
                if ( key[ h ] == id ) return true;
            }
            return false;                                // ( twice in the list: harmless )
        };
        seen( int( i ) );
        for ( int q = off[ i ]; q < off[ i + 1 ]; ++q ) seen( nb[ q ] );
        double sm = 1e300;
        for ( int q = off[ i ]; q < off[ i + 1 ]; ++q ) {
            const int a = img.seed_of( nb[ q ] ), g = img.image_of( nb[ q ] );
            for ( int u = off[ a ]; u < off[ a + 1 ]; ++u ) {
                const int id = img.through( g, nb[ u ] );
                if ( id < 0 || seen( id ) ) continue;
                double e[ 3 ]; pos_of( pd, id, e );
                for ( int d = 0; d < 3; ++d ) e[ d ] -= p[ d ];
                const double d2 = e[ 0 ] * e[ 0 ] + e[ 1 ] * e[ 1 ] + e[ 2 ] * e[ 2 ], rr = d2 + wi - double( pd.weight( id ) );
                if ( rr > 0 && rr * rr >= 4 * R2 * d2 ) { sm = std::min( sm, rr - 2 * RR * std::sqrt( d2 ) ); continue; }
                t.cx.push_back( e[ 0 ] ); t.cy.push_back( e[ 1 ] ); t.cz.push_back( e[ 2 ] ); t.cr.push_back( rr ); t.cand.push_back( id );
            }
        }
        const int nc = int( t.cand.size() );
        t.ch.assign( nc, -1e300 );
        double *__restrict h = t.ch.data();
        const double *__restrict x = t.cx.data(), *__restrict y = t.cy.data(), *__restrict z = t.cz.data();
        for ( int v = 0; v < c.nv; ++v ) {
            const double a = c.x[ v ], b = c.y[ v ], e = c.z[ v ];
            #pragma GCC ivdep
            for ( int k = 0; k < nc; ++k ) { const double s = a * x[ k ] + b * y[ k ] + e * z[ k ]; h[ k ] = s > h[ k ] ? s : h[ k ]; }
        }
        t.hit.clear();
        for ( int k = 0; k < nc; ++k ) { const double s = t.cr[ k ] - 2 * h[ k ]; sm = std::min( sm, s ); if ( s < 0 ) t.hit.push_back( { s, k } ); }
        std::sort( t.hit.begin(), t.hit.end() );
        bool any = false;
        for ( auto &q : t.hit ) { const int k = q.second; any |= c.cut( x[ k ], y[ k ], z[ k ], t.cr[ k ] / 2, t.cand[ k ] ); }
        if ( any ) lvl[ i ] = 2;
        slack[ i ] = any ? -1.f : float( sm );
    }

    /// the facets of `i`, the images of a seed summed: `f( seed, c )`
    template<class F> void rows( SI i, F &&f ) const {
        const Rec &r = rec[ i ];
        const int *a = th[ r.th ].ids.data() + r.beg;
        const double *c = th[ r.th ].cs.data() + r.beg;
        for ( int q = 0; q < r.cnt; ++q ) {
            const int s = img.seed_of( a[ q ] );
            if ( s == i ) continue;
            double v = c[ q ];
            if constexpr ( PER ) {
                bool before = false;
                for ( int u = 0; u < q && ! before; ++u ) before = img.seed_of( a[ u ] ) == s;
                if ( before ) continue;
                for ( int u = q + 1; u < r.cnt; ++u ) if ( img.seed_of( a[ u ] ) == s ) v += c[ u ];
            }
            f( SI( s ), v );
        }
    }
    /// `zone_mode` 4: whether a zone of the grid held more than `SDOT_RINGS_ZSWITCH` ( 8 ) `per_zone` cells at the last sweep ( from the enrolments )
    bool crowded() {
        static const double r = [] { const char *e = std::getenv( "SDOT_RINGS_ZSWITCH" ); return e ? std::atof( e ) : 8.0; }();
        std::vector<int> c( zones.NZ, 0 );
        for ( auto &t : th ) for ( auto &e : t.zt.en ) ++c[ e.first ];
        return *std::max_element( c.begin(), c.end() ) > r * per_zone;
    }

    /// THE WALKS PUT OFF in the pass that ends: the majorants redone ( `prep` ), then each thread walks its own. `false`: an overflow
    template<class P,class Exact,class Prep> bool walk_later( const CpuQueue &queue, const P &pd, Exact &&exact, Prep &&prep ) {
        bool any = false;
        for ( auto &t : th ) any |= ! t.later.empty();
        if ( ! any ) return true;
        prep();
        walk_ready = true;
        queue.run_threads( nt, [&]( int tid ) {
            Th &t = th[ tid ];
            for ( auto [ i, deposit ] : t.later ) if ( ! by_walk( t, tid, pd, i, exact, deposit ) ) break;
            t.later.clear();
        } );
        for ( auto &t : th ) if ( t.overflow ) return false;
        return true;
    }

    /// `prep()`: the tree's majorants of the weights ( outside the threads ), before the first walk when `walk_ready` is false
    template<class P,class Exact,class Blocks,class Prep>
    bool sweep( const CpuQueue &queue, const P &pd, Exact &&exact, Blocks &&for_blocks, Prep &&prep ) {
        const double t0 = clk();
        std::vector<double> tp( 1, t0 );
        auto mark_time = [&] { tp.push_back( clk() ); };
        auto range = [&]( int t, SI N, SI &b, SI &e ) { b = SI( ( long long )( t ) * N / nt ); e = SI( ( long long )( t + 1 ) * N / nt ); };
        auto par = [&]( auto &&f ) { queue.run_threads( nt, f ); };
        auto no_mass = []( int, const Cell3 & ) { return 0.0; };
        auto no_pos = []( long long, double * ) {};
        t_zones = 0;
        if ( ! zones_ready ) {
            double p0[ 3 ]; pos_of( pd, 0, p0 );
            // ( the mass of the density in a cell: by the code of the cells, as if it were the cell of seed 0 )
            auto mass = [&]( int tid, const Cell3 &c ) {
                thread_local Cell3 d;
                if ( flat ) { const double p[ 3 ] = { c.x[ 0 ], c.y[ 0 ], c.z[ 0 ] }; d.copy( c, p ); return rho * d.measure(); }
                d.copy( c, p0 );
                for ( int k = 0; k < d.np; ++k ) d.id[ k ] = -1;
                double m = 0;
                if ( ! exact( tid, SI( 0 ), m, MassOnly{}, []( int ) {}, &d ) ) return 0.0;
                return m;
            };
            zones.MX = zones.MY = zones.MZ = nullptr;
            zones.setup( n, img, base, per_zone, zone_mode == 4 ? 0 : zone_mode, nt, par, mass, [&]( long long i, double *p ) { pos_of( pd, int( i ), p ); } );
            if ( zone_mode >= 3 ) {                      // ( 4: the grid, the middles kept for the switch )
                MX.resize( n ); MY.resize( n ); MZ.resize( n );
                for ( SI i = 0; i < n; ++i ) { double p[ 3 ]; pos_of( pd, int( i ), p ); MX[ i ] = float( p[ 0 ] ); MY[ i ] = float( p[ 1 ] ); MZ[ i ] = float( p[ 2 ] ); }
                zones.MX = MX.data(); zones.MY = MY.data(); zones.MZ = MZ.data();
            }
            bad.assign( zones.NZ, 0 ); exc.assign( zones.NZ, 0 );
            zones_ready = true; zone_sweeps = 0;
            t_zones = clk() - t0;
        } else if ( zone_mode == 4 && zones.mode == 0 && have && zones.ok && crowded() ) {   // a zone holds too many cells: the boxes of the cells from now on
            zones.mode = 3; zone_sweeps = 0;
            const float *mid[ 3 ] = { MX.data(), MY.data(), MZ.data() };
            if ( ! zones.make( nt, par, no_mass, no_pos, mid ) ) zones.ok = false;
            bad.assign( zones.NZ, 0 ); exc.assign( zones.NZ, 0 );
            t_zones = clk() - t0;
        } else if ( zones.mode == 3 && have && zones.ok && remake( ++zone_sweeps ) ) {   // the boxes of the cells of the last sweep
            const float *mid[ 3 ] = { MX.data(), MY.data(), MZ.data() };
            if ( ! zones.make( nt, par, no_mass, no_pos, mid ) ) zones.ok = false;
            bad.assign( zones.NZ, 0 ); exc.assign( zones.NZ, 0 );
            t_zones = clk() - t0;
        }
        if ( ! zones.ok ) have = false;
        if ( ! have && ! walk_ready ) { prep(); walk_ready = true; }   // ( every cell by the walk )
        for ( auto &t : th ) t.later.clear();
        if ( have ) {
            std::vector<float> m0( n ), m1( n );
            queue.run_threads( nt, [&]( int t ) { SI b, e; range( t, n, b, e ); for ( SI i = b; i < e; ++i ) m0[ i ] = float( std::fabs( double( pd.weight( i ) ) - Wp[ i ] ) * ( 1 + 1e-6 ) ); } );
            auto spread = [&]( const std::vector<float> &a, std::vector<float> &r ) {
                queue.run_threads( nt, [&]( int t ) {
                    SI b, e; range( t, n, b, e );
                    for ( SI i = b; i < e; ++i ) { float m = a[ i ]; for ( int q = off[ i ]; q < off[ i + 1 ]; ++q ) m = std::max( m, a[ img.seed_of( nb[ q ] ) ] ); r[ i ] = m; }
                } );
            };
            spread( m0, m1 ); spread( m1, mdw );
        }
        mark_time();
        have_tree = only_walk = false;
        ext.own = ext_mode != 2;
        if ( cell_boxes() && have ) ext.reset( n );
        queue.run_threads( nt, [&]( int tid ) {
            Th &t = th[ tid ];
            t.late.clear(); t.xs = {}; t.t_redo = 0; t.n_redo = t.n_xfail = 0;
            t.zt.enrol = ext_mode >= 7 && have; t.n_full = 0;
            t.zt.hit = 0; if ( tid == 0 ) zones.hit = 0;
            t.zt.reset( zones.NZ ); t.zt.list = true;
            t.ids.clear(); t.cs.clear(); t.doubt.clear();
            t.n_skip = t.n_early = t.n_fail = t.n_thin = 0; t.overflow = false;
            for_blocks( tid, [&]( SI i ) {
                flag[ i ] = 0;
                if ( have ) cell( t, tid, pd, i, exact );
                else by_walk( t, tid, pd, i, exact, false );
                return ! t.overflow;
            } );
        } );
        for ( auto &t : th ) if ( t.overflow ) return false;
        if ( ! walk_later( queue, pd, exact, prep ) ) return false;   // ( while the zones still enrol: their pieces are those of the pass )
        mark_time();
        SI nd = 0, nl = 0, nb_redo = 0;
        int n_open = 0, nbad = 0;
        double t_build = 0; int z_max = 0;
        rejected = false;
        if ( have ) {
            std::vector<SI> doubt;
            std::vector<double> E( zones.NZ ), T( zones.NZ );
            auto marker = [&]( Th &t ) { return [&]( SI k ) { if ( lvl[ k ] < 4 && std::atomic_ref<unsigned char>( flag[ k ] ).exchange( 1 ) == 0 ) t.doubt.push_back( k ); }; };
            auto collect = [&]( std::vector<SI> &l ) { l.clear(); for ( auto &t : th ) { l.insert( l.end(), t.doubt.begin(), t.doubt.end() ); t.doubt.clear(); } };
            auto walk = [&]( bool deposit ) {
                const SI m = SI( doubt.size() );
                pre_off.assign( m + 1, 0 );              // ( their planes set apart: the threads write in the lists the others read )
                for ( SI q = 0; q < m; ++q ) pre_off[ q + 1 ] = pre_off[ q ] + rec[ doubt[ q ] ].cnt;
                pre.resize( pre_off[ m ] );
                std::atomic<SI> next{ 0 };
                if ( m ) queue.run_threads( nt, [&]( int ) {
                    for ( SI b; ( b = next.fetch_add( 16 ) ) < m; )
                        for ( SI q = b; q < std::min( m, b + 16 ); ++q ) {
                            const Rec &r = rec[ doubt[ q ] ];
                            std::copy_n( th[ r.th ].ids.data() + r.beg, r.cnt, pre.data() + pre_off[ q ] );
                        }
                } );
                next = 0;
                if ( m ) queue.run_threads( nt, [&]( int tid ) {
                    Th &t = th[ tid ];
                    for ( SI b; ( b = next.fetch_add( 16 ) ) < m; )
                        for ( SI q = b; q < std::min( m, b + 16 ); ++q )
                            if ( ! by_ext( t, tid, pd, doubt[ q ], exact, deposit, pre.data() + pre_off[ q ], int( pre_off[ q + 1 ] - pre_off[ q ] ) ) ) return;
                } );
                nd += m;
                for ( auto &t : th ) if ( t.overflow ) return false;
                return walk_later( queue, pd, exact, prep );
            };
            auto sum = [&] {
                queue.run_threads( nt, [&]( int t ) {
                    SI b, e; range( t, zones.NZ, b, e );
                    for ( SI z = b; z < e; ++z ) for ( auto &u : th ) { E[ z ] += u.zt.E[ z ]; T[ z ] += u.zt.T[ z ]; }
                } );
            };
            auto judge = [&] {
                int c = 0;
                for ( SI z = 0; z < zones.NZ; ++z ) {
                    const double x = E[ z ] - zones.za[ z ], y = zone_tolerance<3>( T[ z ], zones.za[ z ], zone_area_c( false ) );
                    bad[ z ] = ! ( std::fabs( x ) <= y );
                    exc[ z ] = x + y;
                    c += bad[ z ];
                }
                return c;
            };
            if ( ext_mode >= 7 ) {
                const double tb = clk();
                const int NZ = zones.NZ;
                zbox.resize( size_t( NZ ) * 6 );
                zoff.assign( NZ + 1, 0 );
                for ( int k = 0; k < 6 * NZ; ++k ) { double v = k % 6 < 3 ? 1e300 : -1e300; for ( auto &t : th ) v = k % 6 < 3 ? std::min( v, t.zt.box[ k ] ) : std::max( v, t.zt.box[ k ] ); zbox[ k ] = v; }
                for ( int d = 0; d < 6; ++d ) { hull[ d ] = zbox[ d ]; for ( int z = 1; z < NZ; ++z ) hull[ d ] = d < 3 ? std::min( hull[ d ], zbox[ 6 * z + d ] ) : std::max( hull[ d ], zbox[ 6 * z + d ] ); }
                rbox.resize( size_t( NZ / ZR + 1 ) * 6 );
                for ( int b = 0; b <= NZ / ZR; ++b ) for ( int d = 0; d < 6; ++d ) {
                    double v = d < 3 ? 1e300 : -1e300;
                    for ( int z = b * ZR; z < std::min( NZ, b * ZR + ZR ); ++z ) v = d < 3 ? std::min( v, zbox[ 6 * size_t( z ) + d ] ) : std::max( v, zbox[ 6 * size_t( z ) + d ] );
                    rbox[ 6 * size_t( b ) + d ] = v;
                }
                for ( auto &t : th ) { t.zt.enrol = false; for ( auto &e : t.zt.en ) ++zoff[ e.first + 1 ]; }
                for ( int z = 0; z < NZ; ++z ) { z_max = std::max( z_max, zoff[ z + 1 ] ); zoff[ z + 1 ] += zoff[ z ]; }
                zids.resize( zoff[ NZ ] );
                for ( auto *v : { &zsx, &zsy, &zsz, &zsw } ) v->resize( zoff[ NZ ] );
                zst.assign( NZ, 0 );
                { std::vector<int> at( zoff.begin(), zoff.end() - 1 ); for ( auto &t : th ) for ( auto &e : t.zt.en ) zids[ at[ e.first ]++ ] = e.second; }
                have_tree = true;
                t_build = clk() - tb;
            }
            if ( cell_boxes() ) {
                const double tb = clk();
                ext.build( queue, nt ); have_tree = true;
                t_build = clk() - tb;
                for ( auto &t : th ) doubt.insert( doubt.end(), t.late.begin(), t.late.end() );
                for ( SI i : doubt ) flag[ i ] = 1;
                if ( ! walk( true ) ) return false;
            }
            if ( ext_mode == 4 ) { mark_time(); std::atomic<bool> low{ false }; if ( floor > 0 ) { queue.run_threads( nt, [&]( int t ) { SI b, e; range( t, n, b, e ); bool l = false; for ( SI i = b; i < e; ++i ) l |= A[ i ] < floor; if ( l ) low = true; } ); rejected = low; } } else {
            if ( floor > 0 ) {
                std::atomic<bool> low{ false };
                queue.run_threads( nt, [&]( int t ) { SI b, e; range( t, n, b, e ); bool l = false; for ( SI i = b; i < e; ++i ) l |= A[ i ] < floor; if ( l ) low = true; } );
                rejected = low;
            }
            sum();
            for ( auto &t : th ) zones.hit |= t.zt.hit;
            n_open = zones.mark_open();
            nbad = judge();
            queue.run_threads( nt, [&]( int tid ) {      // what the zones cannot prove
                Th &t = th[ tid ];
                auto mk = marker( t );
                for ( auto i : t.zt.loose ) if ( ! rejected || A[ i ] >= floor ) mk( i );
                if ( n_open ) for ( size_t q = 0; q < t.zt.pc.size(); ++q ) if ( zones.open[ t.zt.pz[ q ] ] && ( ! rejected || A[ t.zt.pc[ q ] ] >= floor ) ) mk( t.zt.pc[ q ] );
            } );
            collect( doubt ); nl = SI( doubt.size() );
            only_walk = ext_mode >= 7;                   // ( a cell that the zones cannot prove: not by them )
            if ( ! walk( false ) ) return false;
            only_walk = false;
            if ( nbad && rejected ) {
                queue.run_threads( nt, [&]( int tid ) {
                    Th &t = th[ tid ];
                    auto mk = marker( t );
                    for ( size_t q = 0; q < t.zt.pc.size(); ) {
                        const int i = t.zt.pc[ q ];
                        double x = 0; bool d = false;
                        for ( ; q < t.zt.pc.size() && t.zt.pc[ q ] == i; ++q ) if ( bad[ t.zt.pz[ q ] ] ) { d = true; x += exc[ t.zt.pz[ q ] ]; }
                        if ( d && A[ i ] >= floor && ! ( A[ i ] - rho_max * x >= floor * ( 1 + 1e-12 ) ) ) mk( i );
                    }
                } );
                collect( doubt );
                if ( ! walk( false ) ) return false;
            } else if ( nbad ) {                         // each cell with a piece in a zone in excess, made again once ( `by_zones` ): exact
                queue.run_threads( nt, [&]( int tid ) {  // ( a cell is in the list of one thread, once )
                    Th &t = th[ tid ];
                    t.doubt.clear();
                    for ( size_t q = 0; q < t.zt.pc.size(); ) {
                        const int i = t.zt.pc[ q ];
                        bool d = false;
                        for ( ; q < t.zt.pc.size() && t.zt.pc[ q ] == i; ++q ) d |= bad[ t.zt.pz[ q ] ] != 0;
                        if ( d && lvl[ i ] < 4 ) t.doubt.push_back( i );
                    }
                } );
                collect( doubt ); nb_redo = SI( doubt.size() );
                if ( ! walk( false ) ) return false;
            }
            }
        }
        mark_time();
        bool any_empty = false;
        if ( ! rejected ) for ( SI i = 0; i < n; ++i ) any_empty |= rec[ i ].cnt == 0;
        if ( trace > 1 ) {
            long long sk = 0, ea = 0, fa = 0;
            for ( auto &t : th ) { sk += t.n_skip; ea += t.n_early; fa += t.n_fail; }
            { long long nth = 0; for ( auto &t : th ) nth += t.n_thin; if ( nth ) std::fprintf( stderr, "RINGSTHIN %lld cells of the pass too thin for the zones: walked\n", nth ); }
            const double f = 1e9 / double( n ), g = 100.0 / double( n );
            typename Extents<3,PER>::Stats x; long long nr = 0, xf = 0, nf = 0; for ( auto &t : th ) nf += t.n_full; double tr = 0;
            for ( auto &t : th ) { x.nodes += t.xs.nodes; x.groups += t.xs.groups; x.cells += t.xs.cells; x.cuts += t.xs.cuts; nr += t.n_redo; xf += t.n_xfail; tr += t.t_redo; }
            const double h = 1.0 / double( std::max( nr, 1ll ) );
            if ( nr ) std::fprintf( stderr, "RINGSEXT mode %d redone %lld ( %.2f %% ) us/redo %.2f | per redo: nodes %.1f groups %.1f cells %.1f cuts %.1f | fail %lld | build ns/cell %.1f full %lld zmax %d zones %d\n", ext_mode, nr, nr * g, tr * h * 1e6, x.nodes * h, x.groups * h, x.cells * h, x.cuts * h, xf, t_build * f, nf, z_max, zones.NZ );
            {                                            // the cells in the zones: how many per zone ( pieces, from the lists ), median, 99 %, max
                std::vector<int> cnt( zones.NZ, 0 );
                long long np = 0;
                for ( auto &t : th ) { np += t.zt.pz.size(); for ( int z : t.zt.pz ) ++cnt[ z ]; }
                std::sort( cnt.begin(), cnt.end() );
                const int NZ = zones.NZ;
                std::fprintf( stderr, "RINGSZONES mode %d zones %d squares %d | pieces/cell %.2f | per zone median %d 99%% %d max %d | make ns/cell %.1f\n", zones.mode, NZ, zones.NG, np / double( n ),
                              cnt[ NZ / 2 ], cnt[ std::min( NZ - 1, int( 0.99 * NZ ) ) ], cnt[ NZ - 1 ], t_zones * f );
            }
            std::fprintf( stderr, "RINGS n %lld D 3 nt %d have %d | ns/cell setup %.0f pass %.0f walks %.0f graph 0 | %% skipped %.1f early %.2f fail %.3f doubtful %.2f | empty %d rejected %d | loose %.2f | zones %d open %d bad %d in bad %lld flat %d\n",
                          ( long long ) n, nt, int( have ), ( tp[ 1 ] - tp[ 0 ] ) * f, ( tp[ 2 ] - tp[ 1 ] ) * f, ( tp[ 3 ] - tp[ 2 ] ) * f, sk * g, ea * g, fa * g, nd * g, int( any_empty ), int( rejected ), nl * g,
                          zones.NZ, n_open, nbad, ( long long ) nb_redo, int( flat ) );
        }
        if ( RingsMem::on() ) {                          // EXPERIMENT: what is held, MB of capacity
            double rc = 0, zt = 0, zp = 0, oc = 0, zc = 0, sc = 0, dl = 0;
            for ( auto &t : th ) {
                rc += RingsMem::mb( t.ids ) + RingsMem::mb( t.cs );
                zt += RingsMem::mb( t.zt.E ) + RingsMem::mb( t.zt.T ) + RingsMem::mb( t.zt.box ) + RingsMem::mb( t.zt.en ) + RingsMem::mb( t.zt.loose );
                zp += RingsMem::mb( t.zt.pc ) + RingsMem::mb( t.zt.pz );
                oc += double( t.zt.oct.size() ) * sizeof( Cell3 ) / 1048576.0;
                sc += RingsMem::mb( t.cand ) + RingsMem::mb( t.cx ) + RingsMem::mb( t.cy ) + RingsMem::mb( t.cz ) + RingsMem::mb( t.cr ) + RingsMem::mb( t.ch ) + RingsMem::mb( t.hit )
                    + RingsMem::mb( t.sv ) + RingsMem::mb( t.vx ) + RingsMem::mb( t.vy ) + RingsMem::mb( t.vz ) + RingsMem::mb( t.vol ) + RingsMem::mb( t.late );
                dl += RingsMem::mb( t.doubt );
            }
            const double per = RingsMem::mb( A ) + RingsMem::mb( Wp ) + RingsMem::mb( slack ) + RingsMem::mb( slackp ) + RingsMem::mb( mdw ) + RingsMem::mb( lvl ) + RingsMem::mb( lvlp ) + RingsMem::mb( flag )
                             + RingsMem::mb( forced ) + RingsMem::mb( rec ) + RingsMem::mb( MX ) + RingsMem::mb( MY ) + RingsMem::mb( MZ );
            const double gr = RingsMem::mb( off ) + RingsMem::mb( nb ), ex = RingsMem::mb( pre ) + RingsMem::mb( pre_off ) + dl;
            zc = RingsMem::mb( zsx ) + RingsMem::mb( zsy ) + RingsMem::mb( zsz ) + RingsMem::mb( zsw ) + RingsMem::mb( zst );
            const double zg = RingsMem::mb( zbox ) + RingsMem::mb( zoff ) + RingsMem::mb( zids ) + RingsMem::mb( rbox ) + RingsMem::mb( bad ) + RingsMem::mb( exc )
                            + RingsMem::mb( zones.za ) + RingsMem::mb( zones.open ) + RingsMem::mb( zones.beyond ) + RingsMem::mb( zones.tree.sq ) + RingsMem::mb( zones.tree.kid ) + RingsMem::mb( zones.tree.zr ) + RingsMem::mb( zones.tree.zd );
            std::fprintf( stderr, "RINGSMEM D 3 n %lld nt %d | MB rec %.0f zt %.0f pieces %.0f oct %.0f zc %.0f scratch %.0f | per-cell %.0f graph %.0f redo %.0f zones %.0f | rss %.0f peak %.0f\n",
                          ( long long ) n, nt, rc, zt, zp, oc, zc, sc, per, gr, ex, zg, RingsMem::rss(), RingsMem::peak() );
        }
        keep = ! rejected && ( ! have || ! any_empty );
        return true;
    }
    /// after the caller has read the facets: they become the guess of the next sweep
    template<class P> void store( const CpuQueue &queue, const P &pd ) {
        if ( ! keep ) return;
        auto kept = [&]( SI i, int q ) { return ! ( trace == 5 && i % 1999 == 0 && q == 0 ); };   // ( 5, a test of the zones: a few cells lose one neighbour )
        auto range = [&]( int t, SI &b, SI &e ) { b = SI( ( long long )( t ) * n / nt ); e = SI( ( long long )( t + 1 ) * n / nt ); };
        off.resize( n + 1 );
        std::vector<SI> sums( nt + 1, 0 );
        queue.run_threads( nt, [&]( int t ) { SI b, e, c = 0; range( t, b, e ); for ( SI i = b; i < e; ++i ) for ( int q = 0; q < rec[ i ].cnt; ++q ) c += kept( i, q ); sums[ t + 1 ] = c; } );
        for ( int t = 0; t < nt; ++t ) sums[ t + 1 ] += sums[ t ];
        nb.resize( sums[ nt ] );
        Wp.resize( n );
        queue.run_threads( nt, [&]( int t ) {
            SI b, e; range( t, b, e );
            int o = int( sums[ t ] );
            for ( SI i = b; i < e; ++i ) {
                off[ i ] = o;
                const Rec &r = rec[ i ];
                for ( int q = 0; q < r.cnt; ++q ) if ( kept( i, q ) ) nb[ o++ ] = th[ r.th ].ids[ r.beg + q ];
                Wp[ i ] = double( pd.weight( i ) );
                if ( trace == 5 && i % 1999 == 0 ) { slack[ i ] = 1e30f; lvl[ i ] = 1; }
            }
        } );
        off[ n ] = int( sums[ nt ] );
        lvlp.resize( n ); slackp.resize( n );
        lvlp.swap( lvl ); slackp.swap( slack );
        have = true;
    }
};

} // namespace sdotplan
} // namespace sdot
