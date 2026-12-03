#pragma once

#include "../cell/Engine.h"
#include "../cell/Pruning.h"
#include "../cell/Plane.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

// EXPERIMENT: the seeds of a cloud ( 2D, equal weights, no periodicity, no groups ) in a HIERARCHY of regular grids. A square that holds
// more than `most` seeds carries a grid of its own, laid over the box of its seeds ( flat clouds get flat grids ).

namespace sdot {
namespace sdotplan {

struct SeedTree {
    struct Grid {
        double x0, y0, h, inv;
        int gx, gy;
        int sq;                                          ///< its first square
        int parent, px, py;                              ///< the square that it is in
        double rx0, ry0, rx1, ry1;                       ///< that square, cut by those of the grids above ( its grid may stick out of theirs ): every seed of it is in this grid
        double bx0, by0, bx1, by1;                       ///< the box of its seeds
        static int at( double v, int g ) { return v > 0 ? ( v < g ? int( v ) : g - 1 ) : 0; }   // ( monotone, clamped )
        int col( double x ) const { return at( ( x - x0 ) * inv, gx ); }
        int row( double y ) const { return at( ( y - y0 ) * inv, gy ); }
    };
    std::vector<Grid> grids;
    std::vector<int> beg, child;                         ///< per square ( `gx gy + 1` starts per grid ): its seeds, its grid or `-1`
    std::vector<int> rank;
    std::vector<double> px, py;
    double slop = 0, per = 2;
    int most = 8, depth = 0;

    size_t bytes() const { return grids.size() * sizeof( Grid ) + ( beg.size() + child.size() + rank.size() ) * 4 + ( px.size() + py.size() ) * 8; }

    void build( const auto &pd, double per_, int most_, double per_top ) {
        const SI n = pd.nb_seeds();
        per = per_; most = most_;
        grids.clear(); beg.clear(); child.clear(); depth = 0;
        rank.resize( n ); px.resize( n ); py.resize( n );
        double s = 0;
        for ( SI k = 0; k < n; ++k ) {
            const auto p = pd.point( k );
            rank[ k ] = int( k ); px[ k ] = double( p[ 0 ] ); py[ k ] = double( p[ 1 ] );
            s = std::max( s, std::max( std::fabs( px[ k ] ), std::fabs( py[ k ] ) ) );
        }
        slop = 4e-12 * s;
        tr.resize( n ); tx.resize( n ); ty.resize( n ); ts.resize( n );
        const double inf = std::numeric_limits<double>::infinity();
        sub( 0, int( n ), -1, 0, 0, -inf, -inf, inf, inf, 0, per_top );
        tr = {}; tx = {}; ty = {}; ts = {};
    }

  private:
    std::vector<int> tr, ts;
    std::vector<double> tx, ty;

    /// the grid of the seeds `[ b, f )`; `-1` if it would be one square
    int sub( int b, int f, int parent, int cx, int cy, double rx0, double ry0, double rx1, double ry1, int level, double want ) {
        Grid g;
        double ax = 1e300, ay = 1e300, bx = -1e300, by = -1e300;
        for ( int k = b; k < f; ++k ) { ax = std::min( ax, px[ k ] ); bx = std::max( bx, px[ k ] ); ay = std::min( ay, py[ k ] ); by = std::max( by, py[ k ] ); }
        const double lx = bx - ax, ly = by - ay, nq = std::max( 1.0, double( f - b ) / want );
        g.h = std::max( std::sqrt( lx * ly / nq ), std::max( lx, ly ) / nq );
        if ( ! ( g.h > 100 * slop ) ) { if ( parent >= 0 ) return -1; g.h = 1; }   // ( the same place, up to rounding )
        g.x0 = ax; g.y0 = ay; g.inv = 1 / g.h;
        g.gx = int( lx * g.inv ) + 1; g.gy = int( ly * g.inv ) + 1;
        if ( parent >= 0 && g.gx * g.gy == 1 ) return -1;
        g.parent = parent; g.px = cx; g.py = cy;
        g.rx0 = rx0; g.ry0 = ry0; g.rx1 = rx1; g.ry1 = ry1;
        g.bx0 = ax - slop; g.by0 = ay - slop; g.bx1 = bx + slop; g.by1 = by + slop;
        const int ns = g.gx * g.gy;
        g.sq = int( beg.size() );
        beg.resize( beg.size() + ns + 1, 0 ); child.resize( beg.size(), -1 );
        const int id = int( grids.size() );
        grids.push_back( g );
        depth = std::max( depth, level + 1 );
        int *o = beg.data() + g.sq;
        for ( int k = b; k < f; ++k ) { ts[ k ] = g.row( py[ k ] ) * g.gx + g.col( px[ k ] ); ++o[ ts[ k ] + 1 ]; }
        o[ 0 ] = b;
        for ( int s = 0; s < ns; ++s ) o[ s + 1 ] += o[ s ];
        {
            std::vector<int> at( o, o + ns );
            for ( int k = b; k < f; ++k ) { const int q = at[ ts[ k ] ]++; tr[ q ] = rank[ k ]; tx[ q ] = px[ k ]; ty[ q ] = py[ k ]; }
        }
        std::copy( tr.begin() + b, tr.begin() + f, rank.begin() + b );
        std::copy( tx.begin() + b, tx.begin() + f, px.begin() + b );
        std::copy( ty.begin() + b, ty.begin() + f, py.begin() + b );
        for ( int s = 0; s < ns && level < 24; ++s ) {
            const int sb = beg[ g.sq + s ], sf = beg[ g.sq + s + 1 ];
            if ( sf - sb <= most ) continue;
            const int x = s % g.gx, y = s / g.gx;
            // ( `sub` moves `beg` and `child` )
            const int c = sub( sb, sf, id, x, y, std::max( rx0, g.x0 + x * g.h ), std::max( ry0, g.y0 + y * g.h ), std::min( rx1, g.x0 + ( x + 1 ) * g.h ), std::min( ry1, g.y0 + ( y + 1 ) * g.h ), level + 1, per );
            child[ g.sq + s ] = c;
        }
        return id;
    }
};

/// from the square of the seed outwards, ring after ring in its grid, then in the grid above around the square just done; a square with a
/// grid of its own is descended into where it meets the circles. Over when the circles stay in the squares done.
template<class TK>
struct ProviderSeedTree {
    struct Frame { int g, x, y, x0, x1, y1, dx, dy; };   ///< a grid being descended: `x` from `x0` to `x1` by `dx`, `y` to `y1` by `dy`
    struct Local {
        bool started = false;
        int  k = 0, stop = 0;
        int  g = 0, cx = 0, cy = 0;                      ///< the grid being climbed, the square around which
        int  r = 0, pos = 8, x0, x1, y0, y1;             ///< the ring, its next square; the squares that the circles meet
        int  side = 4, cur = 0, end = -1;
        double ax, ay, zx, zy;                           ///< the box of the circles
        int  top = 0;
        Frame st[ 26 ];
    };
    const SeedTree &t;
    SI k0;
    double p0[ 2 ];
    TK q0[ 2 ];

    ProviderSeedTree( const SeedTree &t, SI k0, double x, double y ) : t( t ), k0( k0 ), p0{ x, y }, q0{ TK( x ), TK( y ) } {}

    void range( Local &l ) const {
        const auto &g = t.grids[ l.g ];
        l.x0 = g.col( l.ax ); l.x1 = g.col( l.zx ); l.y0 = g.row( l.ay ); l.y1 = g.row( l.zy );
    }

    template<class State> void circles( const State &e, Local &l ) const {
        bool bounded = true;
        if constexpr ( requires { e.bounded; } ) bounded = e.bounded;
        l.ax = l.ay = -1e300; l.zx = l.zy = 1e300;
        if ( ! bounded ) return;
        alignas( 64 ) TK bx[ 8 ], by[ 8 ];
        const TK *vx, *vy;
        if constexpr ( requires { e.vx + e.vx; } ) { e.vx.store_aligned( bx ); e.vy.store_aligned( by ); vx = bx; vy = by; }
        else { vx = e.vx; vy = e.vy; }
        double ax = 1e300, ay = 1e300, zx = -1e300, zy = -1e300;
        for ( int i = 0; i < e.nb; ++i ) {
            const double x = vx[ i ], y = vy[ i ], u = x - p0[ 0 ], v = y - p0[ 1 ], d = std::sqrt( u * u + v * v ) * ( 1 + 1e-12 ) + t.slop;
            ax = std::min( ax, x - d ); zx = std::max( zx, x + d );
            ay = std::min( ay, y - d ); zy = std::max( zy, y + d );
        }
        l.ax = ax; l.ay = ay; l.zx = zx; l.zy = zy;
    }

    template<class State> void open( const State &e, Local &l, int gi, int x, int y ) const {
        const auto &g = t.grids[ gi ];
        const int s = g.sq + y * g.gx + x, b = t.beg[ s ], f = t.beg[ s + 1 ];
        if ( b == f ) return;
        const int c = t.child[ s ];
        Box<TK,2> B;
        if ( c >= 0 ) {
            const auto &q = t.grids[ c ];
            B.lo[ 0 ] = TK( q.bx0 ); B.hi[ 0 ] = TK( q.bx1 ); B.lo[ 1 ] = TK( q.by0 ); B.hi[ 1 ] = TK( q.by1 );
        } else {
            B.lo[ 0 ] = TK( g.x0 + x * g.h - t.slop ); B.hi[ 0 ] = TK( g.x0 + ( x + 1 ) * g.h + t.slop );
            B.lo[ 1 ] = TK( g.y0 + y * g.h - t.slop ); B.hi[ 1 ] = TK( g.y0 + ( y + 1 ) * g.h + t.slop );
        }
        if ( ! can_cut<false,TK,2>( e, q0, TK( 0 ), B ) ) return;
        if ( c < 0 ) { l.k = b; l.stop = f; return; }
        // the squares of the circles, the nearest first
        const auto &q = t.grids[ c ];
        const int x0 = q.col( l.ax ), x1 = q.col( l.zx ), y0 = q.row( l.ay ), y1 = q.row( l.zy );
        const bool fx = 2 * p0[ 0 ] <= q.bx0 + q.bx1, fy = 2 * p0[ 1 ] <= q.by0 + q.by1;
        Frame &w = l.st[ l.top++ ];
        w.g = c;
        w.dx = fx ? 1 : -1; w.x0 = fx ? x0 : x1; w.x1 = fx ? x1 : x0; w.x = w.x0;
        w.dy = fy ? 1 : -1; w.y = fy ? y0 : y1; w.y1 = fy ? y1 : y0;
    }

    template<class State> bool next( const State &e, Local &l, Plane<TK,2> &p ) {
        if ( ! l.started ) {
            l.started = true;
            for ( l.g = 0;; ) {
                const auto &g = t.grids[ l.g ];
                l.cx = g.col( p0[ 0 ] ); l.cy = g.row( p0[ 1 ] );
                const int s = g.sq + l.cy * g.gx + l.cx;
                if ( t.child[ s ] < 0 ) { l.k = t.beg[ s ]; l.stop = t.beg[ s + 1 ]; break; }
                l.g = t.child[ s ];
            }
        }
        for ( ;; ) {
            while ( l.k < l.stop ) {
                const int q = l.k++;
                if ( t.rank[ q ] == k0 ) continue;
                const double p1[ 2 ] = { t.px[ q ], t.py[ q ] };
                p = bisector<TK,2>( p0, 0.0, p1, 0.0, t.rank[ q ] );
                return true;
            }
            if ( l.top ) {                               // a grid being descended
                Frame &w = l.st[ l.top - 1 ];
                const int gi = w.g, x = w.x, y = w.y;
                if ( x != w.x1 ) w.x += w.dx;
                else if ( y != w.y1 ) { w.x = w.x0; w.y += w.dy; }
                else --l.top;                            // ( its last square: out before it is opened, it may push )
                open( e, l, gi, x, y );
                continue;
            }
            if ( l.r == 1 && l.pos < 8 ) {               // the first ring: the sides, then the corners
                static constexpr signed char ox[ 8 ] = { 1, -1, 0, 0, 1, -1, 1, -1 }, oy[ 8 ] = { 0, 0, 1, -1, 1, 1, -1, -1 };
                const int x = l.cx + ox[ l.pos ], y = l.cy + oy[ l.pos ];
                ++l.pos;
                if ( x >= l.x0 && y >= l.y0 && x <= l.x1 && y <= l.y1 ) open( e, l, l.g, x, y );
                continue;
            }
            if ( l.cur <= l.end && l.side < 4 ) {        // a side of a farther ring
                const int c = l.cur++;
                if ( l.side < 2 ) open( e, l, l.g, c, l.side ? l.cy + l.r : l.cy - l.r );
                else              open( e, l, l.g, l.side == 3 ? l.cx + l.r : l.cx - l.r, c );
                continue;
            }
            if ( l.side < 3 && l.r > 1 ) {
                ++l.side;
                const bool hor = l.side < 2;
                const int f = ( hor ? l.cy : l.cx ) + ( l.side & 1 ? l.r : - l.r );
                if ( hor ) { l.cur = std::max( l.x0, l.cx - l.r ); l.end = std::min( l.x1, l.cx + l.r ); if ( f < l.y0 || f > l.y1 ) l.end = l.cur - 1; }
                else       { l.cur = std::max( l.y0, l.cy - l.r + 1 ); l.end = std::min( l.y1, l.cy + l.r - 1 ); if ( f < l.x0 || f > l.x1 ) l.end = l.cur - 1; }
                continue;
            }
            circles( e, l );                             // the next ring, in this grid or in one above
            range( l );
            while ( ! ( l.x0 < l.cx - l.r || l.x1 > l.cx + l.r || l.y0 < l.cy - l.r || l.y1 > l.cy + l.r ) ) {
                const auto &g = t.grids[ l.g ];
                if ( g.parent < 0 || ( l.ax > g.rx0 + t.slop && l.zx < g.rx1 - t.slop && l.ay > g.ry0 + t.slop && l.zy < g.ry1 - t.slop ) ) return false;
                l.cx = g.px; l.cy = g.py; l.g = g.parent; l.r = 0;
                range( l );
            }
            ++l.r;
            if ( l.r == 1 ) l.pos = 0;
            else { l.side = -1; l.cur = 0; l.end = -1; }
        }
    }
};

} // namespace sdotplan
} // namespace sdot
