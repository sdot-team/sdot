#pragma once

// =====================================================================================
// THE SWEEPS OF A 2D SOLVE FROM THE PREVIOUS DIAGRAM ( `Sweep.h`, the default: `SDOT_RINGS=0` turns them off ).
//
// Any density on a bounded convex domain, any group of isometries ( `Images.h` ), doubles: the proof is geometric, the density is
// integrated in the cell afterwards, as everywhere -- in one line when it is constant ( `flat` ). The first sweep is the
// usual one; it leaves the graph of its cells. Every later cell starts from its neighbours there ( ring 1 ), is tested against
// theirs ( 2 hops, the support test: exact for those candidates ).
//
// THE PROOF is in the zones ( `Zones2D.h` ): the areas of the cells add up, or not. Facets prove nothing. Each cell of a zone that does not
// add up is made again ONCE, by the seeds of the zones whose box meets it ( `by_zones` ), which is exact: every cell `S_k` of the pass contains
// the true one and lies in the box of its zone, so a seed whose zone box misses the cell cannot cut it, and every other one is applied. No
// rounds, nothing judged again. The previous graph is only a guess.
//
// A neighbour is an IMAGE `j + n t`, kept as it is in the graph ( the cell's own images too ); two hops compose the images.
//
// GROUPS of seeds: their members always go to the walk ( `forced` ); the cells around are checked like the others.
//
// A cell that stayed in ring 1 skips the support test while the slack it left covers the change of the weights around it.
//
// THE WALKS ( a cell the rings cannot make, or cannot prove ) read the tree's majorants, which the caller redoes only when asked
// ( `Sweep::ensure_majorants`, given as `prep` ): while `walk_ready` is false, a walk is put off ( `Th::later` ) to the end of its
// pass, and the majorants are redone once, if any cell needs them ( `walk_later` ).
// =====================================================================================

#include "Images.h"
#include "Zones2D.h"
#include "Laplacian.h"
#include "RingsMem.h"
#include <loom/support/kernels/CpuQueue.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

namespace sdot {
namespace sdotplan {

template<bool PER>
struct Rings2D {
    static constexpr int CAP = 64, B = 8, KMAX = 12, CM = 96;
    static constexpr double MGC = 1e-13, PC = 16;
    typedef double    V __attribute__(( vector_size( 64 ) ));
    typedef long long M __attribute__(( vector_size( 64 ) ));
    static V vmax( V a, V b ) { return a > b ? a : b; }
    static V vmin( V a, V b ) { return a < b ? a : b; }

    /// the polygon, relative to its seed; edge `e` from vertex `e` to `e + 1`, carried by seed `own[ e ]` ( `< 0`: the box )
    struct Poly {
        int nv = 0, own[ CAP ];
        bool full = false;                               ///< a vertex did not fit: the cell goes to the walk
        double x[ CAP ], y[ CAP ];
        double area() const {
            double a = 0;
            for ( int e = 0; e < nv; ++e ) { const int f = e + 1 == nv ? 0 : e + 1; a += x[ e ] * y[ f ] - y[ e ] * x[ f ]; }
            return a / 2;
        }
        /// n . u <= b
        bool clip( double nx, double ny, double b, int id ) {
            if ( nv == 0 || full ) return false;
            double s[ CAP ];
            bool any = false;
            for ( int e = 0; e < nv; ++e ) { s[ e ] = nx * x[ e ] + ny * y[ e ] - b; any |= s[ e ] > 0; }
            if ( ! any ) return false;
            for ( int e = 0; e < nv; ++e ) if ( own[ e ] == id ) return false;   // ( already cut by it: the signs on its own edge are noise, and would split it )
            double ox[ CAP + 2 ], oy[ CAP + 2 ];
            int oo[ CAP + 2 ], m = 0;
            for ( int e = 0; e < nv; ++e ) {
                const int f = e + 1 == nv ? 0 : e + 1;
                const bool ie = s[ e ] <= 0, jf = s[ f ] <= 0;
                if ( ie ) { ox[ m ] = x[ e ]; oy[ m ] = y[ e ]; oo[ m++ ] = own[ e ]; }
                if ( ie != jf ) {
                    const double t = s[ e ] / ( s[ e ] - s[ f ] );
                    ox[ m ] = x[ e ] + t * ( x[ f ] - x[ e ] ); oy[ m ] = y[ e ] + t * ( y[ f ] - y[ e ] );
                    oo[ m++ ] = ie ? id : own[ e ];
                }
                if ( m > CAP ) { full = true; return false; }
            }
            nv = m;
            for ( int e = 0; e < m; ++e ) { x[ e ] = ox[ e ]; y[ e ] = oy[ e ]; own[ e ] = oo[ e ]; }
            return true;
        }
    };

    struct alignas( 128 ) Th {
        Poly S;
        std::vector<double> cs, cx, cy, cr, ch;
        std::vector<int> ids, cand;
        std::vector<SI> doubt;
        typename Zones2D<PER>::Th zt;                    ///< the zones of the pass
        std::vector<int> sv, zn, known;
        std::vector<double> gx, gy, k2;
        std::vector<std::pair<double,int>> hit;
        long long n_redo = 0, n_xfail = 0, c_zones = 0, c_cells = 0;
        double t_redo = 0;
        long long n_simd = 0, n_scal = 0, n_skip = 0, n_early = 0, n_thin = 0;
        bool overflow = false;
        std::vector<std::pair<SI,bool>> later;           ///< the walks put off ( `walk_ready` ), with their `deposit`
    };
    struct Rec { SI beg = 0; int th = 0, cnt = 0; };

    SI n = 0;
    static constexpr int DM = 32;                        ///< edges of the domain, at most
    bool flat = true;                                    ///< a constant density `rho`: the mass is `rho * area`
    bool isbox = true;
    int ne = 0, dcid[ DM ];                              ///< the domain, counterclockwise; edge `e`: `dnx x + dny y <= db`
    double dx[ DM ], dy[ DM ], dnx[ DM ], dny[ DM ], db[ DM ];
    Images<2,PER> img;
    double size = 0;                                     ///< of the domain
    Zones2D<PER> zones;
    bool zones_ready = false;
    static constexpr double PER_ZONE = 128;              ///< cells per zone
    int ext_mode = [] { const char *e = std::getenv( "SDOT_RINGS_EXT" ); return e ? std::atoi( e ) : 7; }();   ///< default 7. 7: a cell made again looks in the zones whose box it meets ( `by_zones` ); otherwise the walk
    double per_zone = [] { const char *e = std::getenv( "SDOT_RINGS_PZ" ); return e ? std::atof( e ) : PER_ZONE; }();
    int zone_mode = [] { const char *e = std::getenv( "SDOT_RINGS_ZONES" ); return e ? std::atoi( e ) : 4; }();   ///< default 4. the boxes of the zones ( `ZoneTree.h` ); 4: the grid, then the cells ( 3 ) once a zone is crowded
    std::vector<float> MX, MY;                           ///< the middles of the cells ( `zone_mode` 3 )
    double t_zones = 0;
    int zone_sweeps = 0;                                 ///< sweeps since the zones were made ( `zone_mode` 3: made again at 1, 2, 3, 4, 6, 8, 12, 16, 24... )
    static bool remake( int s ) { static const bool every = [] { const char *e = std::getenv( "SDOT_RINGS_ZEVERY" ); return e && std::atoi( e ); }(); if ( every || s <= 4 ) return true; int p = 1; while ( p * 4 <= s ) p *= 2; return s == 2 * p || s == 3 * p; }                                  ///< ( the time to make the zones, this sweep )
    bool only_walk = false;
    std::vector<double> zbox;                            ///< the box of the cells of each zone
    struct Near { int z, ix, iy; };                      ///< a zone whose box meets a square of the grid; the first column, the first row of that box
    std::vector<int> goff;
    std::vector<Near> gz;                                ///< `gz[ goff[ g ] ... ]`: those of the square `g`
    bool direct = false;                                 ///< ( too many of them: all the zones are looked at )
    bool built = false;                                  ///< `zbox ... gz` are those of this sweep
    std::vector<int> zoff, zids;                         ///< the cells of each zone
    std::vector<double> zsx, zsy, zsw;                   ///< their seeds ( images ) and weights, as `zids`, zone by zone when first needed ( `gather` )
    std::vector<unsigned char> zst;                      ///< per zone: 0 not filled, 1 being filled, 2 filled
    std::vector<int> pre;                                ///< the planes of the cells to be made again, before
    std::vector<SI> pre_off;
    std::vector<unsigned char> bad;
    std::vector<double> exc;
    int nt = 1;
    double x0, y0, x1, y1, rho = 1;
    bool have = false;                                   ///< a graph is there
    bool walk_ready = true;                              ///< the tree's majorants are those of `W`: a walk can run now ( see the head of the file )
    std::vector<double> X, Y, W, A, Wp;
    std::vector<float> slack, slackp, mdw;               ///< ( a guess of what can be skipped: the zones say whether it was right )
    std::vector<int> off, nb;
    std::vector<unsigned char> lvl, lvlp, flag, forced;
    std::vector<Rec> rec;
    std::vector<Th> th;
    /// the facets of cell `i`: `f( id, c )`
    void facets( SI i, auto &&f ) const { const Rec &r = rec[ i ]; for ( int q = 0; q < r.cnt; ++q ) f( th[ r.th ].ids[ r.beg + q ], th[ r.th ].cs[ r.beg + q ] ); }
    int trace = 0;
    /// a trial with a mass under `floor` will be refused whatever the rest ( 0: no such rule ). When the pass finds one -- a cell of
    /// the pass contains the true one -- only the LIST of the cells under the floor is asked: `rejected`, no facets, the other
    /// masses are only known to be above
    double floor = 0, rho_max = 0;                       ///< `rho_max`: of the density ( infinite: not known )
    bool rejected = false;

    static double clk() { return std::chrono::duration<double>( std::chrono::steady_clock::now().time_since_epoch() ).count(); }

    bool same_domain( const double *vx, const double *vy, const int *cid, int nv ) const {
        if ( nv != ne ) return false;
        for ( int e = 0; e < ne; ++e ) if ( vx[ e ] != dx[ e ] || vy[ e ] != dy[ e ] || cid[ e ] != dcid[ e ] ) return false;
        return true;
    }
    void setup( SI n_, int nt_, const double *vx, const double *vy, const int *cid, int nv ) {
        n = n_; nt = nt_; ne = nv;
        x0 = y0 = 1e300; x1 = y1 = -1e300;
        for ( int e = 0; e < ne; ++e ) {
            dx[ e ] = vx[ e ]; dy[ e ] = vy[ e ]; dcid[ e ] = cid[ e ];
            x0 = std::min( x0, vx[ e ] ); x1 = std::max( x1, vx[ e ] ); y0 = std::min( y0, vy[ e ] ); y1 = std::max( y1, vy[ e ] );
        }
        isbox = ne == 4;
        for ( int e = 0; e < ne; ++e ) {
            const int f = e + 1 == ne ? 0 : e + 1;
            const double ex = dx[ f ] - dx[ e ], ey = dy[ f ] - dy[ e ], l = std::sqrt( ex * ex + ey * ey );
            dnx[ e ] = ey / l; dny[ e ] = -ex / l;
            db[ e ] = dnx[ e ] * dx[ e ] + dny[ e ] * dy[ e ];
            isbox &= ( dx[ e ] == x0 || dx[ e ] == x1 ) && ( dy[ e ] == y0 || dy[ e ] == y1 );
        }
        size = x1 - x0 + y1 - y0;
        X.resize( n ); Y.resize( n ); W.resize( n ); A.resize( n ); slack.resize( n ); lvl.resize( n ); flag.resize( n ); rec.resize( n );
        mdw.resize( n ); forced.assign( n, 0 );
        th.resize( nt );
        have = false;
        zones_ready = false;
    }
    double area_of_domain() const {
        double a = 0;
        for ( int e = 0; e < ne; ++e ) { const int f = e + 1 == ne ? 0 : e + 1; a += ( dx[ e ] - x0 ) * ( dy[ f ] - y0 ) - ( dy[ e ] - y0 ) * ( dx[ f ] - x0 ); }
        return a / 2;
    }

    void pos_of( int id, double *p ) const { const int s = img.seed_of( id ); const double x[ 2 ] = { X[ s ], Y[ s ] }; img.point( img.image_of( id ), x, p ); }
    int seed_of( int j ) const { return img.seed_of( j ); }
    double w_of( int j ) const { return W[ seed_of( j ) ]; }

    void box( SI i, Poly &p ) const {
        p.nv = ne; p.full = false;
        for ( int e = 0; e < ne; ++e ) { p.x[ e ] = dx[ e ] - X[ i ]; p.y[ e ] = dy[ e ] - Y[ i ]; p.own[ e ] = -1 - e; }   // ( `-1 - e`: the edge of the domain )
    }
    /// the plane of seed `j`, unit normal; `false` on a coincident seed
    bool plane( SI i, SI j, double &nx, double &ny, double &b ) const {
        double q[ 2 ]; pos_of( int( j ), q );
        const double dx = q[ 0 ] - X[ i ], dy = q[ 1 ] - Y[ i ], d2 = dx * dx + dy * dy;
        if ( ! ( d2 > 0 ) ) return false;
        const double im = 1 / std::sqrt( d2 );
        nx = dx * im; ny = dy * im; b = ( d2 + ( W[ i ] - w_of( int( j ) ) ) ) * im / 2;
        return true;
    }

    static double extent( const double *px, const double *py, int nv ) {
        double xa = 1e300, xb = -1e300, ya = 1e300, yb = -1e300;
        for ( int e = 0; e < nv; ++e ) { xa = std::min( xa, px[ e ] ); xb = std::max( xb, px[ e ] ); ya = std::min( ya, py[ e ] ); yb = std::max( yb, py[ e ] ); }
        return xb - xa + yb - ya;
    }
    void neighbours( Th &t, int tid, SI i ) {
        const Poly &p = t.S;
        const double sc = 1e-14 * extent( p.x, p.y, p.nv );
        Rec r{ SI( t.ids.size() ), tid, 0 };
        for ( int e = 0; e < p.nv; ++e ) {
            const int f = e + 1 == p.nv ? 0 : e + 1, j = p.own[ e ];
            const double ex = p.x[ f ] - p.x[ e ], ey = p.y[ f ] - p.y[ e ];
            if ( j < 0 || ! ( std::fabs( ex ) + std::fabs( ey ) > sc ) ) continue;
            double c[ 2 ]; pos_of( j, c );
            const double dx = c[ 0 ] - X[ i ], dy = c[ 1 ] - Y[ i ];
            t.ids.push_back( j );
            t.cs.push_back( rho * std::sqrt( ( ex * ex + ey * ey ) / ( dx * dx + dy * dy ) ) / 2 );
            ++r.cnt;
        }
        rec[ i ] = r;
    }

    /// the coefficient of a facet of the cell that is being recorded in `r` ( the edges are there already; PERIODIC: the sum of the images goes to the first )
    void put( Th &t, Rec &r, int j, double c ) const {
        for ( int q = 0; q < r.cnt; ++q ) if ( seed_of( t.ids[ r.beg + q ] ) == j ) { t.cs[ r.beg + q ] = c; return; }
        t.ids.push_back( j ); t.cs.push_back( c ); ++r.cnt;
    }

    /// THE CELL BY THE WALK: `exact( tid, k, mass, facet, polygon )`, the facets recorded
    template<class Exact> bool by_walk( Th &t, int tid, SI i, Exact &&exact, bool deposit = false ) {
        if ( ! walk_ready ) { t.later.push_back( { i, deposit } ); return true; }
        Rec r{ SI( t.ids.size() ), tid, 0 };
        double mass = 0;
        const bool ok = exact( tid, i, mass, [&]( SI j, double c ) { put( t, r, int( j ), c ); },
                               [&]( const double *vx, const double *vy, const int *cid, int nv ) {
            for ( int e = 0; e < nv && nv >= 3; ++e ) if ( cid[ e ] >= 0 ) { t.ids.push_back( cid[ e ] ); t.cs.push_back( 0 ); ++r.cnt; }
            if ( nv < 3 ) return;
            if ( int( t.cx.size() ) < nv ) { t.cx.resize( nv + 64 ); t.cy.resize( nv + 64 ); }
            for ( int e = 0; e < nv; ++e ) { t.cx[ e ] = vx[ e ] - X[ i ]; t.cy[ e ] = vy[ e ] - Y[ i ]; }
            double a = 0;
            for ( int e = 0; e < nv; ++e ) { const int f = e + 1 == nv ? 0 : e + 1; a += t.cx[ e ] * t.cy[ f ] - t.cy[ e ] * t.cx[ f ]; }
            if ( deposit ) zones.put( t.zt, i, t.cx.data(), t.cy.data(), nv, a / 2, 2e-15 * size );
        } );
        if ( ! ok ) { t.overflow = true; return false; }
        A[ i ] = mass; rec[ i ] = r; lvl[ i ] = 4; slack[ i ] = -1;
        return true;
    }

    /// `S` holds cell `i` with its area: checked, recorded, forgotten
    template<class Exact> void finish( Th &t, int tid, SI i, double area, Exact &&exact, bool deposit = true ) {
        if ( t.S.full ) { ++t.n_early; by_walk( t, tid, i, exact, have && deposit ); return; }
        if ( t.S.nv < 3 ) { A[ i ] = 0; rec[ i ] = Rec{ SI( t.ids.size() ), tid, 0 }; return; }
        if ( deposit ) {
            zones.put( t.zt, i, t.S.x, t.S.y, t.S.nv, area, 0 );
            // a polygon whose area is within the rounding of the zones ( a sliver, or flat: 0 or less ) adds nothing they can see: the walk
            if ( have && ! ( area > 64 * zone_piece_tol( size, 2 * size, zones.hs ) ) ) {
                double r = 0, xa = 1e300, xb = -1e300, ya = 1e300, yb = -1e300;
                for ( int e = 0; e < t.S.nv; ++e ) {
                    r = std::max( r, t.S.x[ e ] * t.S.x[ e ] + t.S.y[ e ] * t.S.y[ e ] );
                    xa = std::min( xa, t.S.x[ e ] ); xb = std::max( xb, t.S.x[ e ] ); ya = std::min( ya, t.S.y[ e ] ); yb = std::max( yb, t.S.y[ e ] );
                }
                if ( ! ( area > 64 * zone_piece_tol( std::sqrt( r ), xb - xa + yb - ya, zones.hs ) ) ) { t.zt.loose.push_back( i ); ++t.n_thin; }
            }
        }
        if ( flat ) {
            A[ i ] = rho * area;
            neighbours( t, tid, i );
            return;
        }
        Rec r{ SI( t.ids.size() ), tid, 0 };             // the density, integrated in the cell by the usual code
        double mass = 0;
        const double sc = 1e-14 * extent( t.S.x, t.S.y, t.S.nv );
        if ( int( t.cx.size() ) < t.S.nv ) { t.cx.resize( t.S.nv + 64 ); t.cy.resize( t.S.nv + 64 ); }
        int m = 0, cid[ CAP ];
        for ( int e = 0; e < t.S.nv; ++e ) {
            const int f = e + 1 == t.S.nv ? 0 : e + 1, j = t.S.own[ e ];
            if ( std::fabs( t.S.x[ f ] - t.S.x[ e ] ) + std::fabs( t.S.y[ f ] - t.S.y[ e ] ) <= sc ) continue;
            t.cx[ m ] = t.S.x[ e ] + X[ i ]; t.cy[ m ] = t.S.y[ e ] + Y[ i ]; cid[ m++ ] = j < 0 ? dcid[ -1 - j ] : j;
        }
        if ( m < 3 ) { A[ i ] = 0; rec[ i ] = r; return; }
        for ( int e = 0; e < m; ++e ) if ( cid[ e ] >= 0 ) { t.ids.push_back( cid[ e ] ); t.cs.push_back( 0 ); ++r.cnt; }
        if ( ! exact( tid, i, mass, [&]( SI j, double c ) { put( t, r, int( j ), c ); },
                      nullptr, t.cx.data(), t.cy.data(), cid, m ) ) { t.overflow = true; return; }
        A[ i ] = mass; rec[ i ] = r;
    }

    /// the seeds of zone `z`, in `zsx, zsy, zsw` from `zoff[ z ]`: filled by the first thread that needs them, shared ( one copy, whatever the threads )
    void gather( int z ) {
        std::atomic_ref<unsigned char> st( zst[ z ] );
        if ( st.load( std::memory_order_acquire ) == 2 ) return;
        unsigned char e = 0;
        if ( st.compare_exchange_strong( e, 1, std::memory_order_acq_rel ) ) {
            for ( int k = zoff[ z ]; k < zoff[ z + 1 ]; ++k ) { double q[ 2 ]; pos_of( zids[ k ], q ); zsx[ k ] = q[ 0 ]; zsy[ k ] = q[ 1 ]; zsw[ k ] = w_of( zids[ k ] ); }
            st.store( 2, std::memory_order_release );
            return;
        }
        while ( st.load( std::memory_order_acquire ) != 2 ) std::this_thread::yield();
    }
    /// the polygon of the planes `pl`, if they follow each other around the cell and no wall cuts it
    bool chain( Th &t, SI i, Poly &c, const int *pl, int cnt ) const {
        if ( cnt < 3 || cnt > 16 ) return false;
        double nx[ 16 ], ny[ 16 ], b[ 16 ];
        for ( int k = 0; k < cnt; ++k ) if ( ! plane( i, pl[ k ], nx[ k ], ny[ k ], b[ k ] ) ) return false;
        bool good = true;
        double r2 = 0;
        for ( int k = 0; k < cnt; ++k ) {                // vertex `k`: where edge `k` starts
            const int p = k ? k - 1 : cnt - 1;
            const double d = nx[ p ] * ny[ k ] - ny[ p ] * nx[ k ], id = 1 / d;
            good &= d > 1e-6;
            c.x[ k ] = ( b[ p ] * ny[ k ] - b[ k ] * ny[ p ] ) * id;
            c.y[ k ] = ( nx[ p ] * b[ k ] - nx[ k ] * b[ p ] ) * id;
            r2 = std::max( r2, c.x[ k ] * c.x[ k ] + c.y[ k ] * c.y[ k ] );
        }
        if ( ! good ) return false;
        const double tol = 1e-12 * std::sqrt( r2 );
        for ( int k = 0; k < cnt; ++k ) {
            const int f = k + 1 == cnt ? 0 : k + 1;
            good &= nx[ k ] * ( c.y[ f ] - c.y[ k ] ) - ny[ k ] * ( c.x[ f ] - c.x[ k ] ) >= - tol;
            for ( int e = 0; e < ne; ++e ) good &= dnx[ e ] * ( c.x[ k ] + X[ i ] ) + dny[ e ] * ( c.y[ k ] + Y[ i ] ) <= db[ e ];
            c.own[ k ] = pl[ k ];
        }
        if ( ! good ) return false;
        c.nv = cnt; c.full = false;
        t.known.assign( pl, pl + cnt );
        return true;
    }
    /// the cell made again, from the planes `pl`, by the cells of the zones whose box it meets: `C_j` is in the box of its zone, and two neighbours touch
    template<class Exact> bool by_zones( Th &t, int tid, SI i, Exact &&exact, const int *pl, int cnt ) {
        if ( ext_mode < 7 || only_walk || forced[ i ] ) return by_walk( t, tid, i, exact );
        const double t0 = clk();
        ++t.n_redo;
        Poly &c = t.S;
        const double p[ 2 ] = { X[ i ], Y[ i ] }, wi = W[ i ];
        double nx, ny, b;
        bool walk = false;
        long long seen = 0;
        t.known.clear();
        if ( ! chain( t, i, c, pl, cnt ) ) {
            t.known.clear();
            box( i, c );
            for ( int k = 0; k < cnt; ++k ) if ( plane( i, pl[ k ], nx, ny, b ) ) { c.clip( nx, ny, b, pl[ k ] ); t.known.push_back( pl[ k ] ); }
        }
        t.known.push_back( int( i ) );
        for ( int g = 0; g < img.nI && ! walk && ! c.full && c.nv; ++g ) {
            double lo[ 2 ], hi[ 2 ], q[ 2 ], R2 = 0;
            auto refresh = [&] {                         // the cell in the image `g`
                t.gx.resize( c.nv ); t.gy.resize( c.nv );
                lo[ 0 ] = lo[ 1 ] = 1e300; hi[ 0 ] = hi[ 1 ] = -1e300; R2 = 0;
                for ( int v = 0; v < c.nv; ++v ) {
                    const double a[ 2 ] = { c.x[ v ], c.y[ v ] }; double u[ 2 ];
                    img.vec( g, a, u );
                    t.gx[ v ] = u[ 0 ]; t.gy[ v ] = u[ 1 ];
                    R2 = std::max( R2, u[ 0 ] * u[ 0 ] + u[ 1 ] * u[ 1 ] );
                    for ( int d = 0; d < 2; ++d ) { lo[ d ] = std::min( lo[ d ], u[ d ] ); hi[ d ] = std::max( hi[ d ], u[ d ] ); }
                }
                for ( int d = 0; d < 2; ++d ) { const double e = 1e-13 * ( std::fabs( q[ d ] ) + hi[ d ] - lo[ d ] + size ); lo[ d ] += q[ d ] - e; hi[ d ] += q[ d ] + e; }
                R2 *= 1 + 1e-12;
            };
            img.point( g, p, q );
            refresh();
            auto meets = [&]( const double *u ) { return ( u[ 0 ] <= hi[ 0 ] ) & ( u[ 1 ] <= hi[ 1 ] ) & ( u[ 2 ] >= lo[ 0 ] ) & ( u[ 3 ] >= lo[ 1 ] ); };
            auto look = [&]( int z ) {                   // `false`: no need to go on
                if ( ! meets( &zbox[ 4 * size_t( z ) ] ) ) return true;
                const int m = zoff[ z + 1 ] - zoff[ z ];
                ++t.c_zones; t.c_cells += m; seen += m;
                if ( seen > 40000 ) { walk = true; return false; }
                gather( z );
                const double *__restrict XX = zsx.data() + zoff[ z ], *__restrict YY = zsy.data() + zoff[ z ], *__restrict WW = zsw.data() + zoff[ z ];
                t.k2.resize( m ); t.sv.clear();
                double *__restrict k2 = t.k2.data();
                const double q0 = q[ 0 ], q1 = q[ 1 ], R4 = 4 * R2, l0 = lo[ 0 ] - q0, l1 = lo[ 1 ] - q1, h0 = hi[ 0 ] - q0, h1 = hi[ 1 ] - q1, pad = 1e-13 * size * size;
                #pragma GCC ivdep
                for ( int k = 0; k < m; ++k ) {          // those whose plane meets the disk of the cell, and its box
                    const double a = XX[ k ] - q0, e = YY[ k ] - q1, d2 = a * a + e * e, r0 = d2 + wi - WW[ k ], rr = std::max( r0, 0. );
                    k2[ k ] = std::min( R4 * d2 - rr * rr, 2 * ( std::max( a * l0, a * h0 ) + std::max( e * l1, e * h1 ) ) - r0 + pad );
                }
                for ( int k = 0; k < m; k += 8 ) {
                    const int e = std::min( k + 8, m );
                    double h = -1e300;
                    for ( int l = k; l < e; ++l ) h = k2[ l ] > h ? k2[ l ] : h;
                    if ( h < 0 ) continue;
                    for ( int l = k; l < e; ++l ) if ( k2[ l ] >= 0 ) {
                        const int zid = zids[ zoff[ z ] + l ], id = g ? ( img.inv[ g ] < 0 ? -1 : img.through( img.inv[ g ], zid ) ) : zid;
                        if ( id < 0 ) continue;
                        bool old = false;
                        for ( int u : t.known ) old |= u == id;
                        if ( ! old ) t.sv.push_back( l );
                    }
                }
                t.hit.clear();
                for ( int k : t.sv ) {                   // then the cell
                    const double a = XX[ k ] - q0, e = YY[ k ] - q1, d2 = a * a + e * e, r0 = d2 + wi - WW[ k ];
                    double h = -1e300;
                    for ( int v = 0; v < c.nv; ++v ) { const double f = a * t.gx[ v ] + e * t.gy[ v ]; h = f > h ? f : h; }
                    const double f = r0 - 2 * h;
                    if ( f < 1e-13 * ( d2 + std::fabs( r0 ) + size * ( std::sqrt( R2 ) + std::sqrt( d2 ) ) ) ) t.hit.push_back( { f, k } );
                }
                std::sort( t.hit.begin(), t.hit.end() );
                bool any = false;
                for ( auto &u : t.hit ) {
                    const int zid = zids[ zoff[ z ] + u.second ], id = g ? ( img.inv[ g ] < 0 ? -1 : img.through( img.inv[ g ], zid ) ) : zid;
                    if ( ! plane( i, id, nx, ny, b ) ) { walk = true; break; }   // ( a seed at the same place: which one keeps the cell is the walk's rule )
                    if ( c.clip( nx, ny, b, id ) ) { any = true; t.known.push_back( id ); }
                    if ( c.full || c.nv == 0 ) break;
                }
                if ( walk || c.full || c.nv == 0 ) return false;
                if ( any ) refresh();
                return true;
            };
            if ( direct ) {                              // each zone once: in the first of the squares that it shares with the cell
                const int xa = zones.column( lo[ 0 ] ), xb = zones.column( hi[ 0 ] ), ya = zones.row( lo[ 1 ] ), yb = zones.row( hi[ 1 ] );
                bool on = true;
                for ( int y = ya; y <= yb && on; ++y )
                    for ( int x = xa; x <= xb && on; ++x )
                        for ( int q = goff[ y * zones.GX + x ]; q < goff[ y * zones.GX + x + 1 ] && on; ++q )
                            if ( std::max( gz[ q ].ix, xa ) == x && std::max( gz[ q ].iy, ya ) == y ) on = look( gz[ q ].z );
            } else
                for ( int z = 0; z < zones.NZ && look( z ); ++z );
        }
        bool ok = true;
        if ( c.full || walk ) { ++t.n_xfail; ok = by_walk( t, tid, i, exact ); }
        else {
            lvl[ i ] = 5; slack[ i ] = -1;
            finish( t, tid, i, c.nv >= 3 ? c.area() : 0, exact, false );
            ok = ! t.overflow;
        }
        t.t_redo += clk() - t0;
        return ok;
    }

    /// a neighbour `a` seen from a cell -- its seed and its image -- and the neighbour `b` of that seed, seen from there ( -1: no such image )
    struct Hop { int a, t; };
    Hop hop_of( int id ) const { return { img.seed_of( id ), img.image_of( id ) }; }
    int seen( const Hop &h, int b ) const { return img.through( h.t, b ); }
    bool skip( SI i ) const { if ( trace == 4 || ( trace == 5 && i % 1999 == 0 ) ) return true; return lvlp[ i ] < 2 && slackp[ i ] > PC * mdw[ i ]; }

    template<class Exact> void scalar( Th &t, int tid, SI i, Exact &&exact ) {
        Poly &p = t.S;
        ++t.n_scal;
        box( i, p );
        double nx, ny, b;
        for ( int q = off[ i ]; q < off[ i + 1 ]; ++q ) if ( plane( i, nb[ q ], nx, ny, b ) ) p.clip( nx, ny, b, nb[ q ] );
        if ( skip( i ) ) { slack[ i ] = float( slackp[ i ] - PC * mdw[ i ] ); ++t.n_skip; }
        else if ( p.nv >= 3 && ! p.full ) {
            int nc = 0;
            for ( int q = off[ i ]; q < off[ i + 1 ]; ++q ) { const int a = seed_of( nb[ q ] ); nc += off[ a + 1 ] - off[ a ]; }
            if ( int( t.cand.size() ) < nc ) { t.cand.resize( nc + 256 ); t.cr.resize( nc + 256 ); t.ch.resize( nc + 256 ); }
            if ( int( t.cx.size() ) < nc ) { t.cx.resize( nc + 256 ); t.cy.resize( nc + 256 ); }
            double r2 = 0;
            for ( int e = 0; e < p.nv; ++e ) r2 = std::max( r2, p.x[ e ] * p.x[ e ] + p.y[ e ] * p.y[ e ] );
            nc = 0;
            for ( int q = off[ i ]; q < off[ i + 1 ]; ++q ) {
                const Hop hop = hop_of( nb[ q ] );
                for ( int u = off[ hop.a ]; u < off[ hop.a + 1 ]; ++u ) {
                    const int id = seen( hop, nb[ u ] );
                    if ( id == i || id < 0 ) continue;
                    double gu[ 2 ], gv[ 2 ]; pos_of( nb[ u ], gu ); img.point( hop.t, gu, gv );
                    const double ex = gv[ 0 ] - X[ i ], ey = gv[ 1 ] - Y[ i ];
                    t.cx[ nc ] = ex; t.cy[ nc ] = ey; t.cand[ nc ] = id; t.ch[ nc ] = -1e300;
                    t.cr[ nc++ ] = ( ex * ex + ey * ey ) * ( 1 + 3 * MGC ) + ( ( W[ i ] - w_of( nb[ u ] ) ) + 2 * MGC * r2 );
                }
            }
            for ( int e = 0; e < p.nv; ++e ) {
                const double ux = 2 * p.x[ e ], uy = 2 * p.y[ e ];
                for ( int c = 0; c < nc; ++c ) { const double v = ux * t.cx[ c ] + uy * t.cy[ c ]; t.ch[ c ] = v > t.ch[ c ] ? v : t.ch[ c ]; }
            }
            double sm = 1e300;
            for ( int c = 0; c < nc; ++c ) sm = std::min( sm, t.cr[ c ] - t.ch[ c ] );
            slack[ i ] = float( sm );
            for ( int c = 0; c < nc && ! p.full; ++c )
                if ( t.ch[ c ] > t.cr[ c ] && plane( i, t.cand[ c ], nx, ny, b ) && p.clip( nx, ny, b, t.cand[ c ] ) ) lvl[ i ] = 2;
        }
        finish( t, tid, i, p.nv >= 3 ? p.area() : 0, exact );
    }

    struct Lot { SI id[ B ]; double nx[ KMAX ][ B ], ny[ KMAX ][ B ], b[ KMAX ][ B ]; int own[ KMAX ][ B ]; };

    /// B cells of K planes in the cyclic order of the previous cell: one vertex per consecutive pair, the support test in the lot
    template<int K,class Exact> void lot( Th &t, int tid, Lot &l, int cnt, Exact &&exact ) {
        V nx[ K ], ny[ K ], bb[ K ], vx[ K ], vy[ K ], sc{}, mn, ar{}, r2{};
        for ( int k = 0; k < K; ++k )
            for ( int x = 0; x < B; ++x ) { const int s = x < cnt ? x : cnt - 1; nx[ k ][ x ] = l.nx[ k ][ s ]; ny[ k ][ x ] = l.ny[ k ][ s ]; bb[ k ][ x ] = l.b[ k ][ s ]; }
        M good = ~M{};
        for ( int x = 0; x < B; ++x ) mn[ x ] = 1e300;
        for ( int k = 0; k < K; ++k ) {
            const int f = k + 1 == K ? 0 : k + 1;
            const V d = nx[ k ] * ny[ f ] - ny[ k ] * nx[ f ], id = 1.0 / d;
            good &= d > 1e-6;
            vx[ k ] = ( bb[ k ] * ny[ f ] - bb[ f ] * ny[ k ] ) * id;
            vy[ k ] = ( nx[ k ] * bb[ f ] - nx[ f ] * bb[ k ] ) * id;
            const V n2 = vx[ k ] * vx[ k ] + vy[ k ] * vy[ k ];
            r2 = vmax( r2, n2 );
        }
        for ( int k = 0; k < K; ++k ) {
            const int p = k == 0 ? K - 1 : k - 1, f = k + 1 == K ? 0 : k + 1;
            mn = vmin( mn, nx[ k ] * ( vy[ k ] - vy[ p ] ) - ny[ k ] * ( vx[ k ] - vx[ p ] ) );   // the length of edge k
            ar += vx[ k ] * vy[ f ] - vy[ k ] * vx[ f ];
        }
        for ( int x = 0; x < B; ++x ) sc[ x ] = std::sqrt( r2[ x ] );
        good &= mn >= -1e-12 * sc;
        V X8, Y8;
        for ( int x = 0; x < B; ++x ) { const SI i = l.id[ x < cnt ? x : cnt - 1 ]; X8[ x ] = X[ i ]; Y8[ x ] = Y[ i ]; }
        for ( int k = 0; k < K; ++k ) { const V u = vx[ k ] + X8, v = vy[ k ] + Y8; if ( isbox ) good &= ( u >= x0 ) & ( u <= x1 ) & ( v >= y0 ) & ( v <= y1 ); else for ( int e = 0; e < ne; ++e ) good &= dnx[ e ] * u + dny[ e ] * v <= db[ e ]; }

        V cdx[ CM ], cdy[ CM ], crr[ CM ];
        M cut[ CM ];
        int cid[ CM ][ B ], nci[ B ] = {}, cm = 0;
        bool gl[ B ], sk[ B ] = {};
        for ( int x = 0; x < B; ++x ) {
            gl[ x ] = x < cnt && good[ x ];
            if ( ! gl[ x ] ) continue;
            const SI i = l.id[ x ];
            if ( skip( i ) ) { sk[ x ] = true; ++t.n_skip; slack[ i ] = float( slackp[ i ] - PC * mdw[ i ] ); continue; }
            const double k1 = 1 + 3 * MGC, k0 = 2 * MGC * r2[ x ];
            int c = 0;
            for ( int q = off[ i ]; q < off[ i + 1 ] && c >= 0; ++q ) {
                const Hop hop = hop_of( nb[ q ] );
                const int a = hop.a, t0 = off[ a ], m = off[ a + 1 ] - t0;
                int pi = -1;                             // ( in the cyclic list of `a`, `i` and its two neighbours are ring 1 already )
                const int me = img.back( int( i ), nb[ q ] );
                for ( int u = 0; u < m; ++u ) pi = nb[ t0 + u ] == me ? u : pi;
                for ( int u = pi < 0 ? 0 : 2; u < ( pi < 0 ? m : m - 1 ); ++u ) {
                    int tu = pi < 0 ? u : pi + u; tu -= tu >= m ? m : 0;
                    const int s = t0 + tu;
                    const int id = seen( hop, nb[ s ] );
                    if ( id == i || id < 0 ) continue;
                    if ( c == CM ) { c = -1; break; }
                    double gu[ 2 ], gv[ 2 ]; pos_of( nb[ s ], gu ); img.point( hop.t, gu, gv );
                    const double ex = gv[ 0 ] - X[ i ], ey = gv[ 1 ] - Y[ i ];
                    cdx[ c ][ x ] = ex; cdy[ c ][ x ] = ey; cid[ c ][ x ] = id;
                    crr[ c ][ x ] = ( ex * ex + ey * ey ) * k1 + ( ( W[ i ] - w_of( nb[ s ] ) ) + k0 );
                    ++c;
                }
            }
            if ( c < 0 ) { gl[ x ] = false; continue; }
            nci[ x ] = c; cm = std::max( cm, c );
        }
        for ( int x = 0; x < B; ++x ) for ( int c = nci[ x ]; c < cm; ++c ) { cdx[ c ][ x ] = 0; cdy[ c ][ x ] = 0; crr[ c ][ x ] = 1e300; }
        V sl; for ( int x = 0; x < B; ++x ) sl[ x ] = 1e300;
        for ( int c = 0; c < cm; ++c ) {
            V h = vx[ 0 ] * cdx[ c ] + vy[ 0 ] * cdy[ c ];
            for ( int k = 1; k < K; ++k ) h = vmax( h, vx[ k ] * cdx[ c ] + vy[ k ] * cdy[ c ] );
            h = 2.0 * h;
            cut[ c ] = h > crr[ c ];
            sl = vmin( sl, crr[ c ] - h );
        }
        for ( int x = 0; x < cnt; ++x ) {
            const SI i = l.id[ x ];
            if ( ! gl[ x ] ) { scalar( t, tid, i, exact ); continue; }
            ++t.n_simd;
            Poly &S = t.S;
            S.nv = K; S.full = false;
            for ( int k = 0; k < K; ++k ) { const int pk = k == 0 ? K - 1 : k - 1; S.x[ k ] = vx[ pk ][ x ]; S.y[ k ] = vy[ pk ][ x ]; S.own[ k ] = l.own[ k ][ x ]; }
            double area = ar[ x ] / 2;
            if ( ! sk[ x ] ) {
                if ( nci[ x ] ) slack[ i ] = float( sl[ x ] );
                bool any = false;
                double px, py, pb;
                for ( int c = 0; c < nci[ x ]; ++c )
                    if ( cut[ c ][ x ] && plane( i, cid[ c ][ x ], px, py, pb ) && S.clip( px, py, pb, cid[ c ][ x ] ) ) any = true;
                if ( any ) { lvl[ i ] = 2; area = S.nv >= 3 ? S.area() : 0; }
            }
            finish( t, tid, i, area, exact );
        }
    }
    template<class Exact> void flush( Th &t, int tid, int K, Lot &l, int cnt, Exact &&exact ) {
        switch ( K ) {
            case 3: lot<3>( t, tid, l, cnt, exact ); break;   case 4: lot<4>( t, tid, l, cnt, exact ); break;
            case 5: lot<5>( t, tid, l, cnt, exact ); break;   case 6: lot<6>( t, tid, l, cnt, exact ); break;
            case 7: lot<7>( t, tid, l, cnt, exact ); break;   case 8: lot<8>( t, tid, l, cnt, exact ); break;
            case 9: lot<9>( t, tid, l, cnt, exact ); break;   case 10: lot<10>( t, tid, l, cnt, exact ); break;
            case 11: lot<11>( t, tid, l, cnt, exact ); break; case 12: lot<12>( t, tid, l, cnt, exact ); break;
        }
    }

    /// ONE SWEEP, the weights in `W` ( tree order ): the areas in `A` ( masses ), the graph and its coefficients read by `facets`.
    /// `false`: the scratch of the walk was too small. `for_blocks( tid, f )`: the seeds dealt to thread `tid`
    /// `zone_mode` 4: whether a zone of the grid held more than `SDOT_RINGS_ZSWITCH` ( 8 ) `per_zone` cells at the last sweep ( from the enrolments )
    bool crowded() {
        static const double r = [] { const char *e = std::getenv( "SDOT_RINGS_ZSWITCH" ); return e ? std::atof( e ) : 8.0; }();
        std::vector<int> c( zones.NZ, 0 );
        for ( auto &t : th ) for ( auto &e : t.zt.en ) ++c[ e.first ];
        return *std::max_element( c.begin(), c.end() ) > r * per_zone;
    }

    /// THE WALKS PUT OFF in the pass that ends: the majorants redone ( `prep` ), then each thread walks its own. `false`: an overflow
    template<class Exact,class Prep> bool walk_later( const CpuQueue &queue, Exact &&exact, Prep &&prep ) {
        bool any = false;
        for ( auto &t : th ) any |= ! t.later.empty();
        if ( ! any ) return true;
        prep();
        walk_ready = true;
        queue.run_threads( nt, [&]( int tid ) {
            Th &t = th[ tid ];
            for ( auto [ i, deposit ] : t.later ) if ( ! by_walk( t, tid, i, exact, deposit ) ) break;
            t.later.clear();
        } );
        for ( auto &t : th ) if ( t.overflow ) return false;
        return true;
    }

    /// `prep()`: the tree's majorants of `W` ( outside the threads ), before the first walk when `walk_ready` is false
    template<class Exact,class Blocks,class Prep>
    bool sweep( const CpuQueue &queue, Exact &&exact, Blocks &&for_blocks, Prep &&prep ) {
        const double t0 = clk();
        auto par = [&]( auto &&f ) { queue.run_threads( nt, f ); };
        t_zones = 0;
        if ( ! zones_ready ) {
            // ( the mass of the density in a polygon: by the code of the cells, as if it were the cell of seed 0 )
            auto mass = [&]( int tid, const double *vx, const double *vy, int nv ) {
                if ( flat ) return rho * Zones2D<PER>::area( vx, vy, nv );
                if ( nv > CAP ) return 0.0;
                int cid[ CAP ];
                for ( int e = 0; e < nv; ++e ) cid[ e ] = dcid[ 0 ];
                double m = 0;
                if ( ! exact( tid, SI( 0 ), m, MassOnly{}, nullptr, vx, vy, cid, nv ) ) return 0.0;
                return m;
            };
            zones.MX = zones.MY = nullptr;
            zones.setup( n, img, X.data(), Y.data(), dx, dy, ne, per_zone, zone_mode == 4 ? 0 : zone_mode, nt, par, mass );
            if ( zone_mode >= 3 ) {                      // ( 4: the grid, the middles kept for the switch )
                MX.resize( n ); MY.resize( n );
                for ( SI i = 0; i < n; ++i ) { MX[ i ] = float( X[ i ] ); MY[ i ] = float( Y[ i ] ); }
                zones.MX = MX.data(); zones.MY = MY.data();
            }
            bad.resize( zones.NZ ); exc.resize( zones.NZ ); zones_ready = true; zone_sweeps = 0;
            t_zones = clk() - t0;
        } else if ( zone_mode == 4 && zones.mode == 0 && have && zones.ok && crowded() ) {   // a zone holds too many cells: the boxes of the cells from now on
            zones.mode = 3; zone_sweeps = 0;
            zones.make( nt, par, []( int, const double *, const double *, int ) { return 0.0; }, MX.data(), MY.data() );
            bad.resize( zones.NZ ); exc.resize( zones.NZ );
            t_zones = clk() - t0;
        } else if ( zones.mode == 3 && have && zones.ok && remake( ++zone_sweeps ) ) {   // the boxes of the cells of the last sweep
            zones.make( nt, par, []( int, const double *, const double *, int ) { return 0.0; }, MX.data(), MY.data() );
            bad.resize( zones.NZ ); exc.resize( zones.NZ );
            t_zones = clk() - t0;
        }
        if ( ! zones.ok ) have = false;                  // ( no proof: no guess )
        if ( ! have && ! walk_ready ) { prep(); walk_ready = true; }   // ( every cell by the walk )
        for ( auto &t : th ) t.later.clear();
        std::vector<double> tp( 1, t0 );
        auto mark = [&] { tp.push_back( clk() ); };
        auto range = [&]( int t, SI N, SI &b, SI &e ) { b = SI( ( long long )( t ) * N / nt ); e = SI( ( long long )( t + 1 ) * N / nt ); };
        if ( have ) {
            std::vector<float> m0( n ), m1( n );
            queue.run_threads( nt, [&]( int t ) {
                SI b, e; range( t, n, b, e );
                for ( SI i = b; i < e; ++i ) m0[ i ] = float( std::fabs( W[ i ] - Wp[ i ] ) * ( 1 + 1e-6 ) );
            } );
            auto spread = [&]( const std::vector<float> &a, std::vector<float> &r ) {
                queue.run_threads( nt, [&]( int t ) {
                    SI b, e; range( t, n, b, e );
                    for ( SI i = b; i < e; ++i ) { float m = a[ i ]; for ( int q = off[ i ]; q < off[ i + 1 ]; ++q ) m = std::max( m, a[ seed_of( nb[ q ] ) ] ); r[ i ] = m; }
                } );
            };
            spread( m0, m1 ); spread( m1, mdw );
        }
        mark();
        only_walk = built = false;
        queue.run_threads( nt, [&]( int tid ) {
            Th &t = th[ tid ];
            t.zt.enrol = have && ext_mode >= 7;
            t.n_redo = t.n_xfail = t.c_zones = t.c_cells = 0; t.t_redo = 0;
            t.zt.reset( zones.NZ );
            t.ids.clear(); t.cs.clear(); t.doubt.clear();
            t.n_simd = t.n_scal = t.n_skip = t.n_early = t.n_thin = 0; t.overflow = false;
            static thread_local Lot lots[ KMAX + 1 ];
            int np[ KMAX + 1 ] = {};
            for_blocks( tid, [&]( SI i ) {
                lvl[ i ] = 1; slack[ i ] = -1; flag[ i ] = 0;
                if ( ! have ) return by_walk( t, tid, i, exact );
                const int K = off[ i + 1 ] - off[ i ];
                if ( K == 0 || forced[ i ] ) { ++t.n_early; by_walk( t, tid, i, exact, true ); return ! t.overflow; }
                if ( K < 3 || K > KMAX ) { scalar( t, tid, i, exact ); return ! t.overflow; }   // ( a corner cell has two neighbours: no walk, the zones prove it as any other )
                Lot &l = lots[ K ];
                const int s = np[ K ];
                l.id[ s ] = i;
                bool ok = true;
                for ( int k = 0; k < K; ++k ) { const int j = nb[ off[ i ] + k ]; l.own[ k ][ s ] = j; ok &= plane( i, j, l.nx[ k ][ s ], l.ny[ k ][ s ], l.b[ k ][ s ] ); }
                if ( ! ok ) { scalar( t, tid, i, exact ); return ! t.overflow; }
                if ( ++np[ K ] == B ) { flush( t, tid, K, l, B, exact ); np[ K ] = 0; }
                return ! t.overflow;
            } );
            for ( int K = 3; K <= KMAX && ! t.overflow; ++K ) if ( np[ K ] ) flush( t, tid, K, lots[ K ], np[ K ], exact );
        } );
        for ( auto &t : th ) if ( t.overflow ) return false;
        if ( ! walk_later( queue, exact, prep ) ) return false;   // ( while the zones still enrol: their pieces are those of the pass )
        for ( auto &t : th ) t.zt.enrol = false;
        mark();
        // ---- the zones, then the cells of those in excess
        SI nd = 0, nl = 0, nb_redo = 0;
        int nbad = 0;
        rejected = false;
        std::vector<SI> doubt;
        auto marker = [&]( Th &t ) { return [&]( SI k ) {
            if ( lvl[ k ] < 4 && std::atomic_ref<unsigned char>( flag[ k ] ).exchange( 1 ) == 0 ) t.doubt.push_back( k );
        }; };
        auto collect = [&]( std::vector<SI> &l ) { l.clear(); for ( auto &t : th ) { l.insert( l.end(), t.doubt.begin(), t.doubt.end() ); t.doubt.clear(); } };
        double t_build = 0;
        int z_max = 0;
        auto build = [&] {                               // the boxes of the zones, their cells, the squares they meet: when a cell is made again
            built = true;
            t_build = clk();
            const int NZ = zones.NZ;
            zbox.resize( size_t( NZ ) * 4 );
            zoff.assign( NZ + 1, 0 );
            queue.run_threads( nt, [&]( int tid ) {      // how many of each thread in each zone
                Th &t = th[ tid ];
                t.zn.assign( NZ, 0 );
                for ( auto &e : t.zt.en ) ++t.zn[ e.first ];
            } );
            queue.run_threads( nt, [&]( int tid ) {      // the boxes, the sizes, and where each thread starts in the zone
                SI zb, ze; range( tid, NZ, zb, ze );
                for ( SI k = 4 * zb; k < 4 * ze; ++k ) { double v = k % 4 < 2 ? 1e300 : -1e300; for ( auto &t : th ) v = k % 4 < 2 ? std::min( v, t.zt.box[ k ] ) : std::max( v, t.zt.box[ k ] ); zbox[ k ] = v; }
                for ( SI z = zb; z < ze; ++z ) { int s = 0; for ( auto &t : th ) { const int c = t.zn[ z ]; t.zn[ z ] = s; s += c; } zoff[ z + 1 ] = s; }
            } );
            for ( int z = 0; z < NZ; ++z ) { z_max = std::max( z_max, zoff[ z + 1 ] ); zoff[ z + 1 ] += zoff[ z ]; }
            zids.resize( zoff[ NZ ] );
            zsx.resize( zoff[ NZ ] ); zsy.resize( zoff[ NZ ] ); zsw.resize( zoff[ NZ ] ); zst.assign( NZ, 0 );
            queue.run_threads( nt, [&]( int tid ) { Th &t = th[ tid ]; for ( auto &e : t.zt.en ) zids[ zoff[ e.first ] + t.zn[ e.first ]++ ] = e.second; } );
            const int NG = zones.NG;
            goff.assign( NG + 1, 0 );
            const size_t most = 32 * size_t( NZ ) + 1024;
            auto squares = [&]( auto &&f ) {
                for ( int z = 0; z < NZ; ++z ) {
                    const double *u = &zbox[ 4 * size_t( z ) ];
                    if ( u[ 0 ] > u[ 2 ] ) continue;
                    const int xa = zones.column( u[ 0 ] ), xb = zones.column( u[ 2 ] ), ya = zones.row( u[ 1 ] ), yb = zones.row( u[ 3 ] );
                    if ( ! f( z, xa, xb, ya, yb ) ) return;
                }
            };
            size_t total = 0;
            squares( [&]( int, int xa, int xb, int ya, int yb ) { total += size_t( xb - xa + 1 ) * ( yb - ya + 1 ); return total <= most; } );
            direct = total <= most;
            if ( direct ) {
                squares( [&]( int, int xa, int xb, int ya, int yb ) { for ( int y = ya; y <= yb; ++y ) for ( int x = xa; x <= xb; ++x ) ++goff[ y * zones.GX + x + 1 ]; return true; } );
                for ( int g = 0; g < NG; ++g ) goff[ g + 1 ] += goff[ g ];
                gz.resize( total );
                std::vector<int> to( goff.begin(), goff.end() - 1 );
                squares( [&]( int z, int xa, int xb, int ya, int yb ) { for ( int y = ya; y <= yb; ++y ) for ( int x = xa; x <= xb; ++x ) gz[ to[ y * zones.GX + x ]++ ] = { z, xa, ya }; return true; } );
            }
            t_build = clk() - t_build;
        };
        auto walk = [&] {
            std::atomic<SI> next{ 0 };
            const SI m = SI( doubt.size() );
            if ( m && have && ext_mode >= 7 && ! only_walk && ! built ) build();
            pre_off.assign( m + 1, 0 );                  // ( their planes set apart: the threads write in the lists the others read )
            for ( SI q = 0; q < m; ++q ) pre_off[ q + 1 ] = pre_off[ q ] + rec[ doubt[ q ] ].cnt;
            pre.resize( pre_off[ m ] );
            for ( SI q = 0; q < m; ++q ) { const Rec &r = rec[ doubt[ q ] ]; std::copy_n( th[ r.th ].ids.data() + r.beg, r.cnt, pre.data() + pre_off[ q ] ); }
            if ( m ) queue.run_threads( nt, [&]( int tid ) {
                for ( SI b; ( b = next.fetch_add( 16 ) ) < m; )
                    for ( SI q = b; q < std::min( m, b + 16 ); ++q )
                        if ( ! by_zones( th[ tid ], tid, doubt[ q ], exact, pre.data() + pre_off[ q ], int( pre_off[ q + 1 ] - pre_off[ q ] ) ) ) return;
            } );
            nd += m;
            for ( auto &t : th ) if ( t.overflow ) return false;
            return walk_later( queue, exact, prep );
        };
        // which zones are in excess ( or are short of something, which cannot be )
        auto judge = [&] {
            std::atomic<int> nb{ 0 };
            queue.run_threads( nt, [&]( int t ) {
                SI b, e; range( t, zones.NZ, b, e );
                int c = 0;
                for ( SI z = b; z < e; ++z ) {
                    double E = - zones.za[ z ], T = 0;
                    for ( auto &u : th ) { E += u.zt.E[ z ]; T += u.zt.T[ z ]; }
                    T = zone_tolerance<2>( T, zones.za[ z ], zone_area_c( isbox && ! PER ) );
                    bad[ z ] = ! ( std::fabs( E ) <= T );   // ( a NaN is bad )
                    exc[ z ] = E + T;
                    c += bad[ z ];
                }
                nb += c;
            } );
            return int( nb );
        };
        if ( have ) {
            zones.hit = 0;
            for ( auto &t : th ) zones.hit |= t.zt.hit;
            const int n_open = zones.mark_open();
            if ( floor > 0 ) {
                std::atomic<bool> low{ false };
                queue.run_threads( nt, [&]( int t ) {
                    SI b, e; range( t, n, b, e );
                    bool l = false;
                    for ( SI i = b; i < e; ++i ) l |= A[ i ] < floor;
                    if ( l ) low = true;
                } );
                rejected = low;
            }
            nbad = judge();
            queue.run_threads( nt, [&]( int tid ) {      // what the zones cannot prove
                Th &t = th[ tid ];
                t.doubt.clear();
                auto mk = marker( t );
                for ( auto i : t.zt.loose ) if ( ! rejected || A[ i ] >= floor ) mk( i );
                if ( n_open ) for ( size_t q = 0; q < t.zt.pc.size(); ++q ) if ( zones.open[ t.zt.pz[ q ] ] && ( ! rejected || A[ t.zt.pc[ q ] ] >= floor ) ) mk( t.zt.pc[ q ] );
            } );
            collect( doubt ); nl = SI( doubt.size() );
            only_walk = true;
            if ( ! walk() ) return false;
            only_walk = false;
            if ( nbad && rejected ) {                    // the cells the floor may catch: what a cell still has to lose is less than its zones' excess
                queue.run_threads( nt, [&]( int tid ) {
                    Th &t = th[ tid ];
                    auto mk = marker( t );
                    for ( size_t q = 0; q < t.zt.pc.size(); ) {
                        const int i = t.zt.pc[ q ];
                        double E = 0; bool d = false;
                        for ( ; q < t.zt.pc.size() && t.zt.pc[ q ] == i; ++q ) if ( bad[ t.zt.pz[ q ] ] ) { d = true; E += exc[ t.zt.pz[ q ] ]; }
                        if ( d && A[ i ] >= floor && ! ( A[ i ] - rho_max * E >= floor * ( 1 + 1e-12 ) ) ) mk( i );
                    }
                } );
                collect( doubt );
                if ( ! walk() ) return false;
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
                if ( ! walk() ) return false;
            }
        }
        mark();
        bool any_empty = false;
        if ( ! rejected ) {
            std::atomic<bool> empty{ false };
            queue.run_threads( nt, [&]( int t ) {
                SI b, e; range( t, n, b, e );
                bool z = false;
                for ( SI i = b; i < e; ++i ) z |= rec[ i ].cnt == 0;   // ( empty as a SET: a density may vanish on a cell )
                if ( z ) empty = true;
            } );
            any_empty = empty;
        }
        mark();
        if ( trace > 1 ) {
            long long si = 0, sc = 0, sk = 0, ea = 0;
            for ( auto &t : th ) { si += t.n_simd; sc += t.n_scal; sk += t.n_skip; ea += t.n_early; }
            const double f = 1e9 / double( n ), g = 100.0 / double( n );
            long long nr = 0, xf = 0, cz = 0, cc = 0, nth = 0; double tr = 0;
            for ( auto &t : th ) nth += t.n_thin;
            if ( nth ) std::fprintf( stderr, "RINGSTHIN %lld cells of the pass too thin for the zones: walked\n", nth );
            for ( auto &t : th ) { nr += t.n_redo; xf += t.n_xfail; cz += t.c_zones; cc += t.c_cells; tr += t.t_redo; }
            if ( nr ) std::fprintf( stderr, "RINGSEXT mode %d redone %lld ( %.2f %% ) us/redo %.2f | per redo: zones %.1f cells %.1f | fail %lld | build ns/cell %.1f zmax %d zones %d\n", ext_mode, nr, nr * g, tr * 1e6 / double( nr ), cz / double( nr ), cc / double( nr ), xf, t_build * f, z_max, zones.NZ );
            {                                            // the cells in the zones: how many per zone ( pieces, from the lists ), median, 99 %, max
                std::vector<int> cnt( zones.NZ, 0 );
                long long np = 0;
                for ( auto &t : th ) { np += t.zt.pz.size(); for ( int z : t.zt.pz ) ++cnt[ z ]; }
                std::sort( cnt.begin(), cnt.end() );
                const int NZ = zones.NZ;
                std::fprintf( stderr, "RINGSZONES mode %d zones %d squares %d | pieces/cell %.2f | per zone median %d 99%% %d max %d | make ns/cell %.1f\n", zones.mode, NZ, zones.NG, np / double( n ),
                              cnt[ NZ / 2 ], cnt[ std::min( NZ - 1, int( 0.99 * NZ ) ) ], cnt[ NZ - 1 ], t_zones * f );
            }
            std::fprintf( stderr, "RINGS n %lld nt %d have %d | ns/cell setup %.0f pass %.0f walks %.0f graph %.0f | %% simd %.1f scalar %.1f skipped %.1f early %.2f doubtful %.2f | empty %d rejected %d | loose %.2f | zones %d open %d bad %d in bad %lld flat %d\n",
                          ( long long ) n, nt, int( have ), ( tp[ 1 ] - tp[ 0 ] ) * f, ( tp[ 2 ] - tp[ 1 ] ) * f, ( tp[ 3 ] - tp[ 2 ] ) * f, ( tp[ 4 ] - tp[ 3 ] ) * f,
                          si * g, sc * g, sk * g, ea * g, nd * g, int( any_empty ), int( rejected ), nl * g, zones.NZ, zones.nb_open, nbad, ( long long ) nb_redo, int( flat ) );
        }
        if ( RingsMem::on() ) {                          // EXPERIMENT: what is held, MB of capacity
            double rc = 0, zt = 0, zp = 0, zc = 0, sc = 0, dl = 0;
            for ( auto &t : th ) {
                rc += RingsMem::mb( t.ids ) + RingsMem::mb( t.cs );
                zt += RingsMem::mb( t.zt.E ) + RingsMem::mb( t.zt.T ) + RingsMem::mb( t.zt.box ) + RingsMem::mb( t.zt.en ) + RingsMem::mb( t.zt.loose );
                zp += RingsMem::mb( t.zt.pc ) + RingsMem::mb( t.zt.pz );
                sc += RingsMem::mb( t.cx ) + RingsMem::mb( t.cy ) + RingsMem::mb( t.cand ) + RingsMem::mb( t.cr ) + RingsMem::mb( t.ch ) + RingsMem::mb( t.zn )
                    + RingsMem::mb( t.gx ) + RingsMem::mb( t.gy ) + RingsMem::mb( t.k2 ) + RingsMem::mb( t.sv ) + RingsMem::mb( t.known ) + RingsMem::mb( t.hit );
                dl += RingsMem::mb( t.doubt );
            }
            const double per = RingsMem::mb( X ) + RingsMem::mb( Y ) + RingsMem::mb( W ) + RingsMem::mb( A ) + RingsMem::mb( Wp ) + RingsMem::mb( slack ) + RingsMem::mb( slackp ) + RingsMem::mb( mdw )
                             + RingsMem::mb( lvl ) + RingsMem::mb( lvlp ) + RingsMem::mb( flag ) + RingsMem::mb( forced ) + RingsMem::mb( rec ) + RingsMem::mb( MX ) + RingsMem::mb( MY );
            const double gr = RingsMem::mb( off ) + RingsMem::mb( nb ), ex = RingsMem::mb( pre ) + RingsMem::mb( pre_off ) + RingsMem::mb( doubt ) + dl;
            zc = RingsMem::mb( zsx ) + RingsMem::mb( zsy ) + RingsMem::mb( zsw ) + RingsMem::mb( zst );
            const double zg = RingsMem::mb( zbox ) + RingsMem::mb( zoff ) + RingsMem::mb( zids ) + RingsMem::mb( goff ) + RingsMem::mb( gz ) + RingsMem::mb( bad ) + RingsMem::mb( exc )
                            + RingsMem::mb( zones.za ) + RingsMem::mb( zones.open ) + RingsMem::mb( zones.beyond ) + RingsMem::mb( zones.tree.sq ) + RingsMem::mb( zones.tree.kid ) + RingsMem::mb( zones.tree.zr ) + RingsMem::mb( zones.tree.zd );
            std::fprintf( stderr, "RINGSMEM D 2 n %lld nt %d | MB rec %.0f zt %.0f pieces %.0f zc %.0f scratch %.0f | per-cell %.0f graph %.0f redo %.0f zones %.0f | doubt %zu | rss %.0f peak %.0f\n",
                          ( long long ) n, nt, rc, zt, zp, zc, sc, per, gr, ex, zg, doubt.capacity(), RingsMem::rss(), RingsMem::peak() );
        }
        keep = ! rejected && ( ! have || ! any_empty );                        // ( a diagram with empty cells is a poor guess: the older one stays )
        return true;
    }
    bool keep = false;
    /// after the caller has read the facets: they become the guess of the next sweep
    void store( const CpuQueue &queue ) {
        if ( ! keep ) return;
        auto first = [&]( SI i ) { int r = -1; facets( i, [&]( int id, double ) { if ( r < 0 ) r = id; } ); return r; };
        auto kept = [&]( SI i, int id ) { return trace == 5 ? ! ( i % 1999 == 0 && id == first( i ) ) : trace != 4 || ( ( seed_of( id ) ^ i ) & 1 ) == 0; };   // ( 5: a few cells lose one neighbour, and the facets locate nothing: the zones alone; 4, a test of the proof: a guess with the cells of the other half left out )
        off.resize( n + 1 );
        std::vector<SI> sums( nt + 1, 0 );
        auto range = [&]( int t, SI &b, SI &e ) { b = SI( ( long long )( t ) * n / nt ); e = SI( ( long long )( t + 1 ) * n / nt ); };
        queue.run_threads( nt, [&]( int t ) {
            SI b, e, c = 0; range( t, b, e );
            for ( SI i = b; i < e; ++i ) { off[ i ] = int( c ); facets( i, [&]( int id, double ) { c += kept( i, id ); } ); }
            sums[ t + 1 ] = c;
        } );
        for ( int t = 0; t < nt; ++t ) sums[ t + 1 ] += sums[ t ];
        nb.resize( sums[ nt ] );
        queue.run_threads( nt, [&]( int t ) {
            SI b, e; range( t, b, e );
            int o = int( sums[ t ] );
            for ( SI i = b; i < e; ++i ) { off[ i ] = o; facets( i, [&]( int id, double ) { if ( kept( i, id ) ) nb[ o++ ] = id; } ); }
        } );
        off[ n ] = int( sums[ nt ] );
        lvlp.resize( n ); slackp.resize( n );
        lvlp.swap( lvl ); slackp.swap( slack ); Wp.resize( n ); Wp.swap( W );
        have = true;
    }
};

} // namespace sdotplan
} // namespace sdot
