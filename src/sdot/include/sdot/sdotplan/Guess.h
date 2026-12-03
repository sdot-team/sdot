#pragma once

#include "Voronoi.h"
#include "SeedTree.h"
#include <map>
#include <array>
#include <chrono>
#include <string>
#include <cstdio>
#include <cstdint>
#include <functional>

// EXPERIMENT ( measures only, `SDOT_RINGS_GUESS` ): the cells of a Voronoi diagram cut by LIKELY neighbours, without proof. What each guess
// costs, how many cells are wrong ( too large ), how many zones would see it. Unit square, 1 thread, no periodicity, no groups.

namespace sdot {
namespace sdotplan {

/// the 3 x 3 squares around the seed. `TEST`: a square that cannot cut is skipped
template<class TK,bool TEST>
struct Guess3x3 {
    struct Local { int pos = -1, k = 0, stop = 0; };
    const SeedGrid &g; SI k0; double p0[ 2 ]; TK q0[ 2 ]; int cx, cy;
    Guess3x3( const SeedGrid &g, SI k0, double x, double y ) : g( g ), k0( k0 ), p0{ x, y }, q0{ TK( x ), TK( y ) }, cx( g.col( x ) ), cy( g.row( y ) ) {}
    template<class State> bool next( const State &e, Local &l, Plane<TK,2> &p ) const {
        static constexpr signed char ox[ 9 ] = { 0, 1, -1, 0, 0, 1, -1, 1, -1 }, oy[ 9 ] = { 0, 0, 0, 1, -1, 1, 1, -1, -1 };
        for ( ;; ) {
            while ( l.k < l.stop ) {
                const int q = l.k++;
                if ( g.rank[ q ] == k0 ) continue;
                const double p1[ 2 ] = { g.px[ q ], g.py[ q ] };
                p = bisector<TK,2>( p0, 0.0, p1, 0.0, g.rank[ q ] );
                return true;
            }
            if ( ++l.pos >= 9 ) return false;
            const int x = cx + ox[ l.pos ], y = cy + oy[ l.pos ];
            if ( x < 0 || y < 0 || x >= g.gx || y >= g.gy ) continue;
            const size_t s = size_t( y ) * g.gx + x;
            if ( g.beg[ s ] == g.beg[ s + 1 ] ) continue;
            if constexpr ( TEST ) if ( l.pos ) {
                Box<TK,2> B;
                B.lo[ 0 ] = TK( g.x0 + x * g.h ); B.hi[ 0 ] = TK( g.x0 + ( x + 1 ) * g.h ); B.lo[ 1 ] = TK( g.y0 + y * g.h ); B.hi[ 1 ] = TK( g.y0 + ( y + 1 ) * g.h );
                if ( ! can_cut<false,TK,2>( e, q0, TK( 0 ), B ) ) continue;
            }
            l.k = g.beg[ s ]; l.stop = g.beg[ s + 1 ];
        }
    }
};

/// the walk of the tree, over after `most` boxes refused in a row
template<class PD,class TK>
struct GuessWalk {
    struct Local { bool started = false; int top = 0, no = 0; SI k = 0, stop = 0; SI stack[ 66 ]; };
    using TF = typename PD::TF;
    const PD &pd; SI k0; int most; SI depth = 0; double p0[ 2 ]; TK q0[ 2 ];
    GuessWalk( const PD &pd, SI k0, int most ) : pd( pd ), k0( k0 ), most( most ) {
        const auto p = pd.point( k0 );
        for ( int d = 0; d < 2; ++d ) { p0[ d ] = double( p[ d ] ); q0[ d ] = TK( p[ d ] ); }
        for ( SI m = SI( pd.tree.node_begin.shape( 0 ) ); m; m >>= 1 ) ++depth;
    }
    double proximity( SI n ) const {
        double r = 0;
        for ( int d = 0; d < 2; ++d ) { const double e = std::max( 0.0, std::max( double( pd.tree.node_box( n, 0, d ) ) - p0[ d ], p0[ d ] - double( pd.tree.node_box( n, 1, d ) ) ) ); r += e * e; }
        return r;
    }
    template<class State> bool next( const State &e, Local &l, Plane<TK,2> &p ) const {
        if ( ! l.started ) {
            l.started = true;
            SI nd = 0;
            for ( SI h = depth; h > 1; --h ) {
                const SI lc = nd + 1, rc = nd + ( SI( 1 ) << ( h - 1 ) );
                if ( k0 < SI( pd.tree.node_end( lc ) ) ) { l.stack[ l.top++ ] = ( rc << 6 ) | ( h - 1 ); nd = lc; }
                else                                     { l.stack[ l.top++ ] = ( lc << 6 ) | ( h - 1 ); nd = rc; }
            }
            l.k = SI( pd.tree.node_begin( nd ) ); l.stop = SI( pd.tree.node_end( nd ) );
        }
        for ( ;; ) {
            while ( l.k < l.stop ) {
                const SI k = l.k++;
                if ( k == k0 ) continue;
                const auto r = pd.point( k );
                const double p1[ 2 ] = { double( r[ 0 ] ), double( r[ 1 ] ) };
                p = bisector<TK,2>( p0, 0.0, p1, 0.0, int( k ) );
                return true;
            }
            if ( l.top == 0 || l.no >= most ) return false;
            const SI en = l.stack[ --l.top ], n = en >> 6, h = en & 63, b = SI( pd.tree.node_begin( n ) ), f = SI( pd.tree.node_end( n ) );
            if ( b >= f ) continue;
            Box<TK,2> B;
            for ( int d = 0; d < 2; ++d ) { B.lo[ d ] = TK( pd.tree.node_box( n, 0, d ) ); B.hi[ d ] = TK( pd.tree.node_box( n, 1, d ) ); }
            if ( ! can_cut<false,TK,2>( e, q0, TK( 0 ), B ) ) { ++l.no; continue; }
            l.no = 0;
            if ( h <= 1 ) { l.k = b; l.stop = f; continue; }
            const SI lc = n + 1, rc = n + ( SI( 1 ) << ( h - 1 ) );
            const bool ln = proximity( lc ) <= proximity( rc );
            l.stack[ l.top++ ] = ( ( ln ? rc : lc ) << 6 ) | ( h - 1 );
            l.stack[ l.top++ ] = ( ( ln ? lc : rc ) << 6 ) | ( h - 1 );
        }
    }
};

/// one seed out of `m` of the order, its diagram, and the seeds of each coarse cell
struct Coarse {
    int m = 0, nc = 0;
    std::vector<double> cx, cy;                          ///< the coarse seeds
    std::vector<int> aoff, adj;                          ///< their neighbours
    std::vector<int> cell;                               ///< of each seed
    std::vector<int> beg, rank;                          ///< the seeds of each coarse cell
    std::vector<double> px, py, box;                     ///< their positions; their boxes
    double t_diag = 0, t_find = 0, t_list = 0, steps = 0;
    struct Seeds { const std::vector<double> &x, &y; SI nb_seeds() const { return SI( x.size() ); } struct P { double v[ 2 ]; double operator[]( int d ) const { return v[ d ]; } }; P point( SI k ) const { return { { x[ k ], y[ k ] } }; } };
    static double clk() { return std::chrono::duration<double>( std::chrono::steady_clock::now().time_since_epoch() ).count(); }

    /// `cells( seeds, f )`: `f( k, ids, nb )` for each cell of the diagram of the coarse seeds
    void build( const std::vector<double> &X, const std::vector<double> &Y, int m_, auto &&cells ) {
        const double t0 = clk();
        const int n = int( X.size() );
        m = m_; nc = ( n + m - 1 ) / m;
        cx.resize( nc ); cy.resize( nc );
        for ( int c = 0; c < nc; ++c ) { const int k = std::min( n - 1, c * m + m / 2 ); cx[ c ] = X[ k ]; cy[ c ] = Y[ k ]; }
        aoff.assign( nc + 1, 0 ); adj.clear(); adj.reserve( size_t( nc ) * 7 );
        cells( Seeds{ cx, cy }, [&]( int c, const int *ids, int nb ) { for ( int e = 0; e < nb; ++e ) if ( ids[ e ] >= 0 ) adj.push_back( ids[ e ] ); aoff[ c + 1 ] = int( adj.size() ); } );
        const double t1 = clk();
        cell.resize( n );
        long long st = 0;
        for ( int k = 0; k < n; ++k ) {                  // the nearest coarse seed, downhill from that of its block ( a Delaunay graph has no trap )
            int c = std::min( nc - 1, k / m );
            auto d2 = [&]( int q ) { const double u = cx[ q ] - X[ k ], v = cy[ q ] - Y[ k ]; return u * u + v * v; };
            double b = d2( c );
            for ( ;; ) {
                int w = -1;
                ++st;
                for ( int a = aoff[ c ]; a < aoff[ c + 1 ]; ++a ) { const double d = d2( adj[ a ] ); if ( d < b ) { b = d; w = adj[ a ]; } }
                if ( w < 0 ) break;
                c = w;
            }
            cell[ k ] = c;
        }
        steps = double( st ) / n;
        const double t2 = clk();
        beg.assign( nc + 1, 0 ); rank.resize( n ); px.resize( n ); py.resize( n );
        for ( int k = 0; k < n; ++k ) ++beg[ cell[ k ] + 1 ];
        for ( int c = 0; c < nc; ++c ) beg[ c + 1 ] += beg[ c ];
        std::vector<int> o( beg.begin(), beg.end() - 1 );
        box.resize( size_t( nc ) * 4 );
        for ( int c = 0; c < nc; ++c ) { box[ 4 * c ] = box[ 4 * c + 1 ] = 1e300; box[ 4 * c + 2 ] = box[ 4 * c + 3 ] = -1e300; }
        for ( int k = 0; k < n; ++k ) {
            const int c = cell[ k ], q = o[ c ]++;
            rank[ q ] = k; px[ q ] = X[ k ]; py[ q ] = Y[ k ];
            double *b = box.data() + 4 * c;
            b[ 0 ] = std::min( b[ 0 ], X[ k ] ); b[ 1 ] = std::min( b[ 1 ], Y[ k ] ); b[ 2 ] = std::max( b[ 2 ], X[ k ] ); b[ 3 ] = std::max( b[ 3 ], Y[ k ] );
        }
        t_diag = t1 - t0; t_find = t2 - t1; t_list = clk() - t2;
    }
};

/// the seeds of the coarse cell of the seed, then of its neighbours. `TEST`: a coarse cell whose box of seeds cannot cut is skipped
template<class TK,bool TEST>
struct GuessCoarse {
    struct Local { int pos = -2, k = 0, stop = 0; };
    const Coarse &c; SI k0; double p0[ 2 ]; TK q0[ 2 ]; int own;
    GuessCoarse( const Coarse &c, SI k0, double x, double y ) : c( c ), k0( k0 ), p0{ x, y }, q0{ TK( x ), TK( y ) }, own( c.cell[ k0 ] ) {}
    template<class State> bool next( const State &e, Local &l, Plane<TK,2> &p ) const {
        for ( ;; ) {
            while ( l.k < l.stop ) {
                const int q = l.k++;
                if ( c.rank[ q ] == k0 ) continue;
                const double p1[ 2 ] = { c.px[ q ], c.py[ q ] };
                p = bisector<TK,2>( p0, 0.0, p1, 0.0, c.rank[ q ] );
                return true;
            }
            int g;
            if ( l.pos == -2 ) { g = own; l.pos = c.aoff[ own ]; }
            else {
                if ( l.pos == c.aoff[ own + 1 ] ) return false;
                g = c.adj[ l.pos++ ];
                if ( c.beg[ g ] == c.beg[ g + 1 ] ) continue;
                if constexpr ( TEST ) {
                    const double *b = c.box.data() + 4 * g;
                    Box<TK,2> B;
                    for ( int d = 0; d < 2; ++d ) { B.lo[ d ] = TK( b[ d ] ); B.hi[ d ] = TK( b[ 2 + d ] ); }
                    if ( ! can_cut<false,TK,2>( e, q0, TK( 0 ), B ) ) continue;
                }
            }
            l.k = c.beg[ g ]; l.stop = c.beg[ g + 1 ];
        }
    }
};

/// the seeds of the coarse cell of the seed, then more only if the cell STICKS OUT of it. `MODE` 1: the whole ring as soon as it sticks out
/// somewhere; 2: the coarse neighbours on whose side it does; 3: the coarse cells that hold its vertices, until no new one; 4: 3, then the
/// rings of all these, by the boxes of seeds
template<class TK,int MODE>
struct GuessOver {
    static constexpr int most = 64;
    struct Local { int stage = 0, pos = 0, a = -1, k = 0, stop = 0, ns = 0; int seen[ most ]; };
    const Coarse &c; SI k0; double p0[ 2 ]; TK q0[ 2 ]; int own;
    GuessOver( const Coarse &c, SI k0, double x, double y ) : c( c ), k0( k0 ), p0{ x, y }, q0{ TK( x ), TK( y ) }, own( c.cell[ k0 ] ) {}

    template<class State> bool beyond( const State &e, int g ) const {       // a vertex nearer to the coarse seed `g` than to its own
        Box<TK,2> B;
        B.lo[ 0 ] = B.hi[ 0 ] = TK( c.cx[ g ] ); B.lo[ 1 ] = B.hi[ 1 ] = TK( c.cy[ g ] );
        const TK o[ 2 ] = { TK( c.cx[ own ] ), TK( c.cy[ own ] ) };
        return can_cut<false,TK,2>( e, o, TK( 0 ), B );
    }
    template<class State> bool box_cuts( const State &e, int g ) const {
        const double *b = c.box.data() + 4 * g;
        Box<TK,2> B;
        for ( int d = 0; d < 2; ++d ) { B.lo[ d ] = TK( b[ d ] ); B.hi[ d ] = TK( b[ 2 + d ] ); }
        return can_cut<false,TK,2>( e, q0, TK( 0 ), B );
    }
    static bool known( const Local &l, int g ) { for ( int i = 0; i < l.ns; ++i ) if ( l.seen[ i ] == g ) return true; return false; }
    void open( Local &l, int g ) const { if ( l.ns < most ) l.seen[ l.ns++ ] = g; l.k = c.beg[ g ]; l.stop = c.beg[ g + 1 ]; }

    /// a coarse cell that holds a vertex and has not been seen, -1 if there is none
    template<class State> int at_a_vertex( const State &e, const Local &l ) const {
        alignas( 64 ) TK bx[ 8 ], by[ 8 ];
        const TK *vx, *vy;
        if constexpr ( requires { e.vx + e.vx; } ) { e.vx.store_aligned( bx ); e.vy.store_aligned( by ); vx = bx; vy = by; }
        else { vx = e.vx; vy = e.vy; }
        int g = own;                                     // ( from a vertex to the next: the walk starts where the last one ended )
        for ( int i = 0; i < e.nb; ++i ) {
            const double x = vx[ i ], y = vy[ i ];
            auto d2 = [&]( int q ) { const double u = c.cx[ q ] - x, v = c.cy[ q ] - y; return u * u + v * v; };
            for ( double b = d2( g ); ; ) {
                int w = -1;
                for ( int a = c.aoff[ g ]; a < c.aoff[ g + 1 ]; ++a ) { const double d = d2( c.adj[ a ] ); if ( d < b ) { b = d; w = c.adj[ a ]; } }
                if ( w < 0 ) break;
                g = w;
            }
            if ( ! known( l, g ) ) return g;
        }
        return -1;
    }

    template<class State> bool next( const State &e, Local &l, Plane<TK,2> &p ) const {
        for ( ;; ) {
            while ( l.k < l.stop ) {
                const int q = l.k++;
                if ( c.rank[ q ] == k0 ) continue;
                const double p1[ 2 ] = { c.px[ q ], c.py[ q ] };
                p = bisector<TK,2>( p0, 0.0, p1, 0.0, c.rank[ q ] );
                return true;
            }
            if ( l.stage == 0 ) { l.stage = 1; l.pos = c.aoff[ own ]; open( l, own ); continue; }
            if constexpr ( MODE <= 2 ) {
                if ( MODE == 1 && l.stage == 1 ) {
                    bool out = false;
                    for ( int a = c.aoff[ own ]; a < c.aoff[ own + 1 ] && ! out; ++a ) out = beyond( e, c.adj[ a ] );
                    if ( ! out ) return false;
                    l.stage = 2;
                }
                if ( l.pos == c.aoff[ own + 1 ] ) return false;
                const int g = c.adj[ l.pos++ ];
                if ( c.beg[ g ] == c.beg[ g + 1 ] ) continue;
                if ( MODE == 2 ? ! beyond( e, g ) : ! box_cuts( e, g ) ) continue;
                l.k = c.beg[ g ]; l.stop = c.beg[ g + 1 ];
            } else {
                if ( l.ns == most ) return false;
                if ( l.stage == 1 ) {
                    const int g = at_a_vertex( e, l );
                    if ( g >= 0 ) { open( l, g ); continue; }
                    if ( MODE == 3 ) return false;
                    l.stage = 2; l.pos = 0; l.a = c.aoff[ l.seen[ 0 ] ];
                    l.stop = l.k = 0; nb_vertex_cells( l );
                }
                const int g0 = l.seen[ l.pos ];
                if ( l.a == c.aoff[ g0 + 1 ] ) { if ( ++l.pos == l.stage - 1 ) return false; l.a = c.aoff[ l.seen[ l.pos ] ]; continue; }
                const int g = c.adj[ l.a++ ];
                if ( c.beg[ g ] == c.beg[ g + 1 ] || known( l, g ) || ! box_cuts( e, g ) ) continue;
                open( l, g );
            }
        }
    }
    static void nb_vertex_cells( Local &l ) { l.stage = l.ns + 1; }          // the rings of the first `stage - 1` ones
};

/// the neighbours of a first guess, then theirs
template<class TK>
struct GuessTwoHops {
    struct Local { int q = 0, stage = 0, a = 0, b = 0; };
    const std::vector<double> &X, &Y; const std::vector<int> &off, &ids; SI k0; double p0[ 2 ];
    template<class State> bool next( const State &, Local &l, Plane<TK,2> &p ) const {
        const int b0 = off[ k0 ], e0 = off[ k0 + 1 ];
        auto give = [&]( int j ) { const double p1[ 2 ] = { X[ j ], Y[ j ] }; p = bisector<TK,2>( p0, 0.0, p1, 0.0, j ); return true; };
        if ( l.q < e0 - b0 ) return give( ids[ b0 + l.q++ ] );
        for ( ;; ) {
            while ( l.a < l.b ) {
                const int j = ids[ l.a++ ];
                if ( j == k0 ) continue;
                bool known = false;                      // ( its own; those seen through an earlier neighbour come twice, cheaply )
                for ( int q = b0; q < e0; ++q ) known |= ids[ q ] == j;
                if ( ! known ) return give( j );
            }
            if ( b0 + l.stage == e0 ) return false;
            const int j = ids[ b0 + l.stage++ ];
            l.a = off[ j ]; l.b = off[ j + 1 ];
        }
    }
};

using Pts = std::vector<std::array<double,2>>;
inline double area_of( const Pts &p ) { double a = 0; for ( size_t i = 0; i < p.size(); ++i ) { const auto &u = p[ i ], &v = p[ i + 1 == p.size() ? 0 : i + 1 ]; a += ( u[ 0 ] - p[ 0 ][ 0 ] ) * ( v[ 1 ] - p[ 0 ][ 1 ] ) - ( u[ 1 ] - p[ 0 ][ 1 ] ) * ( v[ 0 ] - p[ 0 ][ 0 ] ); } return a / 2; }
/// the part of `p` in `a x + b y <= c`
inline Pts cut_by( const Pts &p, double a, double b, double c ) {
    Pts r;
    for ( size_t i = 0; i < p.size(); ++i ) {
        const auto &u = p[ i ], &v = p[ i + 1 == p.size() ? 0 : i + 1 ];
        const double s = a * u[ 0 ] + b * u[ 1 ] - c, t = a * v[ 0 ] + b * v[ 1 ] - c;
        if ( s <= 0 ) r.push_back( u );
        if ( ( s <= 0 ) != ( t <= 0 ) ) { const double w = s / ( s - t ); r.push_back( { u[ 0 ] + w * ( v[ 0 ] - u[ 0 ] ), u[ 1 ] + w * ( v[ 1 ] - u[ 1 ] ) } ); }
    }
    return r;
}

/// everything. `c`: a cell to work in; `load( c )`: the domain; `exact( k, c )`: the right cell
template<class PD,class Local,class TK>
void guess_probe( const PD &pd, Local &c, auto &&load, auto &&exact ) {
    const int n = int( pd.nb_seeds() );
    auto clk = [] { return Coarse::clk(); };
    std::vector<double> X( n ), Y( n );
    for ( int k = 0; k < n; ++k ) { const auto p = pd.point( k ); X[ k ] = double( p[ 0 ] ); Y[ k ] = double( p[ 1 ] ); }
    auto poly = [&] { Pts r; for ( int e = 0; e < c.nb; ++e ) r.push_back( { c.vx[ e ], c.vy[ e ] } ); return r; };
    std::vector<double> area0( n );
    std::vector<int> off0( n + 1, 0 ), ids0;
    for ( int k = 0; k < n; ++k ) { exact( k, c ); area0[ k ] = area_of( poly() ); for ( int e = 0; e < c.nb; ++e ) if ( c.cid[ e ] >= 0 ) ids0.push_back( c.cid[ e ] ); off0[ k + 1 ] = int( ids0.size() ); }

    auto diagram_of = [&]( const auto &seeds, auto &&f ) {   // ( the coarse diagrams: by the hierarchy of grids )
        SeedTree st; st.build( seeds, 4, 12, 1.5 );
        for ( int k = 0; k < int( seeds.nb_seeds() ); ++k ) {
            load( c );
            const auto p = seeds.point( k );
            ProviderSeedTree<TK> g( st, k, p[ 0 ], p[ 1 ] );
            run<true>( c, g );
            f( k, c.cid, c.nb );
        }
    };

    // ---- the zones: a regular grid, or the coarse cells
    struct Zones { int nz = 0, gx = 0, gy = 0; Coarse c; std::vector<Pts> poly; std::vector<double> area; std::vector<int> of; };
    auto regular = [&]( int pz ) {
        Zones z; z.gx = z.gy = std::max( 1, int( std::lround( std::sqrt( double( n ) / pz ) ) ) ); z.nz = z.gx * z.gy; z.area.assign( z.nz, 1.0 / z.nz ); z.of.resize( n );
        for ( int k = 0; k < n; ++k ) z.of[ k ] = std::min( z.gy - 1, int( Y[ k ] * z.gy ) ) * z.gx + std::min( z.gx - 1, int( X[ k ] * z.gx ) );
        return z;
    };
    auto coarse = [&]( int pz ) {
        Zones z;
        std::vector<Pts> ps;
        z.c.build( X, Y, pz, [&]( const auto &s, auto &&f ) { diagram_of( s, [&]( int k, const int *ids, int nb ) { ps.push_back( poly() ); f( k, ids, nb ); } ); } );
        z.nz = z.c.nc; z.poly = std::move( ps ); z.of = z.c.cell;
        for ( auto &p : z.poly ) z.area.push_back( area_of( p ) );
        return z;
    };
    std::vector<std::pair<std::string,Zones>> zs;
    const bool over = std::atoi( std::getenv( "SDOT_RINGS_GUESS" ) ) >= 2;
    for ( int pz : { 8, 16, 128 } ) { if ( ! over ) zs.push_back( { "regular " + std::to_string( pz ), regular( pz ) } ); zs.push_back( { "coarse " + std::to_string( pz ), coarse( pz ) } ); }
    for ( auto &[ name, z ] : zs ) { std::vector<int> h( z.nz ); for ( int k = 0; k < n; ++k ) ++h[ z.of[ k ] ]; std::sort( h.begin(), h.end() ); std::fprintf( stderr, "GUESSZONES %-12s zones %d cells per zone: median %d, 99 %% %d, max %d\n", name.c_str(), z.nz, h[ z.nz / 2 ], h[ size_t( z.nz ) * 99 / 100 ], h.back() ); }

    /// excess of `p` in each zone, added with sign
    auto spread = [&]( const Zones &z, int k, const Pts &p, double sign, std::map<int,double> &ex ) {
        if ( z.poly.empty() ) {
            double ax = 9, ay = 9, bx = -9, by = -9;
            for ( auto &v : p ) { ax = std::min( ax, v[ 0 ] ); bx = std::max( bx, v[ 0 ] ); ay = std::min( ay, v[ 1 ] ); by = std::max( by, v[ 1 ] ); }
            for ( int y = std::max( 0, int( ay * z.gy ) ); y <= std::min( z.gy - 1, int( by * z.gy ) ); ++y ) {
                const Pts r = cut_by( cut_by( p, 0, -1, - double( y ) / z.gy ), 0, 1, double( y + 1 ) / z.gy );
                for ( int x = std::max( 0, int( ax * z.gx ) ); x <= std::min( z.gx - 1, int( bx * z.gx ) ); ++x ) {
                    const Pts q = cut_by( cut_by( r, -1, 0, - double( x ) / z.gx ), 1, 0, double( x + 1 ) / z.gx );
                    if ( q.size() > 2 ) ex[ y * z.gx + x ] += sign * area_of( q );
                }
            }
        } else {
            std::vector<int> todo{ z.of[ k ] }, seen{ z.of[ k ] };
            while ( ! todo.empty() ) {
                const int g = todo.back(); todo.pop_back();
                Pts q = p;
                for ( int a = z.c.aoff[ g ]; a < z.c.aoff[ g + 1 ] && q.size() > 2; ++a ) {
                    const int j = z.c.adj[ a ];
                    const double u = z.c.cx[ j ] - z.c.cx[ g ], v = z.c.cy[ j ] - z.c.cy[ g ];
                    q = cut_by( q, u, v, ( u * ( z.c.cx[ j ] + z.c.cx[ g ] ) + v * ( z.c.cy[ j ] + z.c.cy[ g ] ) ) / 2 );
                }
                if ( q.size() < 3 ) continue;
                ex[ g ] += sign * area_of( q );
                for ( int a = z.c.aoff[ g ]; a < z.c.aoff[ g + 1 ]; ++a ) if ( std::find( seen.begin(), seen.end(), z.c.adj[ a ] ) == seen.end() ) { seen.push_back( z.c.adj[ a ] ); todo.push_back( z.c.adj[ a ] ); }
            }
        }
    };

    std::vector<int> off( n + 1, 0 ), ids;
    /// the time of the cells ( the best of 4 ), then what is wrong. `extra`: ns per cell spent before
    auto method = [&]( const char *name, double extra, auto &&prov, bool report = true ) {
        double best = 1e300, sum = 0;
        for ( int r = 0; r < 4; ++r ) {
            const double t = clk();
            for ( int k = 0; k < n; ++k ) { load( c ); auto f = prov( k ); run<true>( c, f ); sum += c.vx[ 0 ]; }
            best = std::min( best, clk() - t );
        }
        long long np = 0;
        std::vector<std::pair<int,Pts>> wrong;
        ids.clear();
        for ( int k = 0; k < n; ++k ) {
            load( c );
            CountPlanes<DECAYED_TYPE_OF( prov( k ) )> f{ prov( k ), np };
            run<true>( c, f );
            for ( int e = 0; e < c.nb; ++e ) if ( c.cid[ e ] >= 0 ) ids.push_back( c.cid[ e ] );
            off[ k + 1 ] = int( ids.size() );
            const Pts p = poly();
            if ( std::fabs( area_of( p ) - area0[ k ] ) > 1e-9 * area0[ k ] ) wrong.push_back( { k, p } );
        }
        // facets seen from one side only: the two cells
        std::vector<char> as( n, 0 );
        for ( int k = 0; k < n; ++k ) for ( int q = off[ k ]; q < off[ k + 1 ]; ++q ) { const int j = ids[ q ]; bool back = false; for ( int r = off[ j ]; r < off[ j + 1 ]; ++r ) back |= ids[ r ] == k; if ( ! back ) as[ k ] = as[ j ] = 1; }
        long long fl = 0, hit = 0;
        for ( int k = 0; k < n; ++k ) fl += as[ k ];
        for ( auto &w : wrong ) hit += as[ w.first ];
        if ( ! report ) return;
        std::fprintf( stderr, "GUESS %-18s cells %7.1f + before %6.1f = %7.1f ns | planes %5.1f | wrong cells %.4f %% | one-sided cells %.3f %%, wrong ones among them %.2f %%", name, best * 1e9 / n, extra, best * 1e9 / n + extra, double( np ) / n,
                      100.0 * double( wrong.size() ) / n, 100.0 * double( fl ) / n, wrong.empty() ? 0.0 : 100.0 * double( hit ) / double( wrong.size() ) );
        if ( wrong.size() > size_t( n ) / 3 ) { std::fprintf( stderr, " | ( zones not looked at )%s\n", sum == 0.1 ? "." : "" ); return; }
        for ( auto &[ zn, z ] : zs ) {
            std::vector<double> ex( z.nz, 0.0 );
            long long touched = 0, wide = 0;                 // zones where one wrong cell is seen; cells seen in more than 16
            for ( auto &w : wrong ) {
                std::map<int,double> one;
                spread( z, w.first, w.second, 1, one ); exact( w.first, c ); spread( z, w.first, poly(), -1, one );
                int t = 0;
                for ( auto &[ g, x ] : one ) { ex[ g ] += x; t += std::fabs( x ) > 1e-11 * z.area[ g ]; }
                touched += t; wide += t > 16;
            }
            long long bad = 0, in = 0;
            std::vector<char> b( z.nz, 0 );
            for ( int g = 0; g < z.nz; ++g ) if ( std::fabs( ex[ g ] ) > 1e-11 * z.area[ g ] ) { b[ g ] = 1; ++bad; }
            for ( int k = 0; k < n; ++k ) in += b[ z.of[ k ] ];
            std::fprintf( stderr, " | %s: bad zones %.2f %% cells in them %.2f %% ( %.1f zones per wrong cell, %lld wrong cells in > 16 )", zn.c_str(), 100.0 * double( bad ) / z.nz, 100.0 * double( in ) / n, wrong.empty() ? 0.0 : double( touched ) / double( wrong.size() ), wide );
        }
        std::fprintf( stderr, "%s\n", sum == 0.1 ? "." : "" );
    };

    const bool spike = std::getenv( "SDOT_RINGS_VORNOGRID" ) != nullptr;
    double best_grid = 0;
    std::vector<int> o1, i1;
    auto two_hops = [&]( const char *name, double before ) {     // from the lists that `method` has just left
        o1 = off; i1 = ids;
        method( name, before, [&]( int k ) { return GuessTwoHops<TK>{ X, Y, o1, i1, k, { X[ k ], Y[ k ] } }; } );
    };
    if ( ! spike && ! over ) for ( double per : { 1.0, 1.5, 2.0, 3.0 } ) {
        SeedGrid g; double tb = 1e300;
        for ( int r = 0; r < 3; ++r ) { const double t = clk(); g.build( pd, per ); tb = std::min( tb, clk() - t ); }
        char nm[ 64 ];
        std::snprintf( nm, 64, "3x3 per %g", per );       method( nm, tb * 1e9 / n, [&]( int k ) { return Guess3x3<TK,false>( g, k, X[ k ], Y[ k ] ); } );
        std::snprintf( nm, 64, "3x3 per %g tested", per ); method( nm, tb * 1e9 / n, [&]( int k ) { return Guess3x3<TK,true>( g, k, X[ k ], Y[ k ] ); } );
        if ( per <= 1.5 ) { std::snprintf( nm, 64, "  + two hops" ); two_hops( nm, best_grid ); }
    }
    for ( int most : { 1, 2, 4, 6, 10 } ) if ( ! over ) {
        char nm[ 64 ]; std::snprintf( nm, 64, "walk stop %d", most );
        method( nm, 0, [&]( int k ) { return GuessWalk<PD,TK>( pd, k, most ); } );
        if ( most <= 2 ) two_hops( "  + two hops", 0 );
    }
    for ( int m : over ? std::vector<int>{ 4, 6, 8, 12, 16, 24 } : std::vector<int>{ 2, 3, 4, 6, 8 } ) {
        Coarse co; double td = 1e300, tf = 1e300, tl = 1e300;
        for ( int r = 0; r < 3; ++r ) { co.build( X, Y, m, diagram_of ); td = std::min( td, co.t_diag ); tf = std::min( tf, co.t_find ); tl = std::min( tl, co.t_list ); }
        std::fprintf( stderr, "GUESSCOARSE 1 out of %d: ns per fine cell: diagram %.1f, attach %.1f ( %.2f steps ), lists %.1f\n", m, td * 1e9 / n, tf * 1e9 / n, co.steps, tl * 1e9 / n );
        char nm[ 64 ]; const double before = ( td + tf + tl ) * 1e9 / n;
        if ( ! over ) { std::snprintf( nm, 64, "coarse %d", m ); method( nm, before, [&]( int k ) { return GuessCoarse<TK,false>( co, k, X[ k ], Y[ k ] ); } ); }
        std::snprintf( nm, 64, "coarse %d tested", m ); method( nm, before, [&]( int k ) { return GuessCoarse<TK,true>( co, k, X[ k ], Y[ k ] ); } );
        if ( over ) {
            std::snprintf( nm, 64, "over %d any", m );      method( nm, before, [&]( int k ) { return GuessOver<TK,1>( co, k, X[ k ], Y[ k ] ); } );
            std::snprintf( nm, 64, "over %d side", m );     method( nm, before, [&]( int k ) { return GuessOver<TK,2>( co, k, X[ k ], Y[ k ] ); } );
            std::snprintf( nm, 64, "over %d vertices", m ); method( nm, before, [&]( int k ) { return GuessOver<TK,3>( co, k, X[ k ], Y[ k ] ); } );
            std::snprintf( nm, 64, "over %d v+rings", m );  method( nm, before, [&]( int k ) { return GuessOver<TK,4>( co, k, X[ k ], Y[ k ] ); } );
        }
    }
}

} // namespace sdotplan
} // namespace sdot
