#pragma once

#include "../cell/Engine.h"
#include "../cell/Providers.h"
#include "../cell/Pruning.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

// EXPERIMENT: the cells of a diagram whose weights are ALL EQUAL ( the start of Newton ).
//   A  `UnweightedSeeds`: the tree walked without majorants
//   B  `SeedGrid`: a regular grid of seeds, looked at square by square around the seed ( 2D, no periodicity, no groups )

namespace sdot {
namespace sdotplan {

/// the storage, its weights forgotten
template<class PD>
struct UnweightedSeeds : PD {
    static constexpr bool has_weights = false;
    using TF = typename PD::TF;
    TF weight( SI ) const { return TF( 0 ); }
    template<class TK> auto provider( SI k0 ) const { return ProviderBsp<UnweightedSeeds,TK,PD::ct_dim,false,false>( *this, k0 ); }
};

/// the same, the final neighbours proposed first ( the best that a start from the neighbours could do )
template<class PD>
struct HintedSeeds : UnweightedSeeds<PD> {
    const std::vector<int> &off, &ids;
    int memo_counts( SI k ) const { return off[ k + 1 ] - off[ k ]; }
    int memo_nbrs( SI k, int q ) const { return ids[ off[ k ] + q ]; }
    template<class TK> auto provider( SI k0 ) const { return ProviderBsp<HintedSeeds,TK,PD::ct_dim,false,true>( *this, k0 ); }
};

/// the final neighbours alone: no proof, the cost of the cuts
template<class PD,class TK>
struct ProviderFinalOnly {
    struct Local { int q = 0; };
    const PD &pd; const int *b, *e; double p0[ 2 ];
    template<class State> bool next( const State &, Local &l, Plane<TK,2> &p ) const {
        if ( b + l.q == e ) return false;
        const int j = b[ l.q++ ];
        const auto r = pd.point( j );
        const double p1[ 2 ] = { double( r[ 0 ] ), double( r[ 1 ] ) };
        p = bisector<TK,2>( p0, 0.0, p1, 0.0, j );
        return true;
    }
};

/// the seeds sorted by square; `per` seeds per square on average
struct SeedGrid {
    double x0 = 0, y0 = 0, h = 1, inv = 1, slop = 0;
    int gx = 1, gy = 1;
    bool morton = false;                                 ///< squares stored in Morton order ( near squares near in memory ), else by rows
    std::vector<int> beg, rank;

    static size_t spread( unsigned v ) { size_t r = v; r = ( r | r << 16 ) & 0x0000FFFF0000FFFFull; r = ( r | r << 8 ) & 0x00FF00FF00FF00FFull; r = ( r | r << 4 ) & 0x0F0F0F0F0F0F0F0Full; r = ( r | r << 2 ) & 0x3333333333333333ull; r = ( r | r << 1 ) & 0x5555555555555555ull; return r; }
    size_t sq( int x, int y ) const { return morton ? spread( unsigned( x ) ) | spread( unsigned( y ) ) << 1 : size_t( y ) * gx + x; }
    std::vector<double> px, py;

    static int at( double v, int g ) { return v > 0 ? ( v < g ? int( v ) : g - 1 ) : 0; }   // ( monotone, clamped )
    int col( double x ) const { return at( ( x - x0 ) * inv, gx ); }
    int row( double y ) const { return at( ( y - y0 ) * inv, gy ); }

    void build( const auto &pd, double per ) {
        const SI n = pd.nb_seeds();
        const double inf = std::numeric_limits<double>::infinity();
        double ax = inf, ay = inf, bx = -inf, by = -inf;
        std::vector<double> X( n ), Y( n );
        for ( SI k = 0; k < n; ++k ) {
            const auto p = pd.point( k );
            X[ k ] = double( p[ 0 ] ); Y[ k ] = double( p[ 1 ] );
            ax = std::min( ax, X[ k ] ); bx = std::max( bx, X[ k ] ); ay = std::min( ay, Y[ k ] ); by = std::max( by, Y[ k ] );
        }
        const double lx = bx - ax, ly = by - ay, nq = std::max( 1.0, double( n ) / per );
        h = std::max( std::sqrt( lx * ly / nq ), std::max( lx, ly ) / std::min( nq, 46000.0 ) );
        if ( ! ( h > 0 ) ) h = 1;
        x0 = ax; y0 = ay; inv = 1 / h;
        gx = int( lx * inv ) + 1; gy = int( ly * inv ) + 1;
        slop = 1e-12 * ( std::fabs( ax ) + std::fabs( bx ) + std::fabs( ay ) + std::fabs( by ) + h );
        size_t ns = size_t( gx ) * gy;
        if ( morton ) { size_t m = 1; while ( m < size_t( std::max( gx, gy ) ) ) m *= 2; ns = m * m; }
        beg.assign( ns + 1, 0 );
        std::vector<int> sq( n );
        for ( SI k = 0; k < n; ++k ) { sq[ k ] = int( this->sq( col( X[ k ] ), row( Y[ k ] ) ) ); ++beg[ sq[ k ] + 1 ]; }
        for ( size_t g = 0; g + 1 < beg.size(); ++g ) beg[ g + 1 ] += beg[ g ];
        std::vector<int> o( beg.begin(), beg.end() - 1 );
        rank.resize( n ); px.resize( n ); py.resize( n );
        for ( SI k = 0; k < n; ++k ) { const int q = o[ sq[ k ] ]++; rank[ q ] = int( k ); px[ q ] = X[ k ]; py[ q ] = Y[ k ]; }
    }
};

inline long long vor_stat[ 4 ] = {};
inline unsigned long long vor_cyc[ 6 ] = {};             ///< ( `V & 64` ): cycles in see, in the boxes of ring 1, of farther rings; calls
#if defined( __x86_64__ )
inline unsigned long long vor_tsc() { unsigned lo, hi; __asm__ volatile( "rdtsc" : "=a"( lo ), "=d"( hi ) ); return ( ( unsigned long long ) hi << 32 ) | lo; }
#else
inline unsigned long long vor_tsc() { return 0; }
#endif                     ///< ( measures, 1 thread ): cells, rings past the first, seeds refused by the point test, `see` calls

/// square after square, ring after ring around the seed; over when the ring covers every circle through the seed around a vertex.
/// `V & 1`: before `see`, the squared test of the covering ( no square root, SIMD ); `V & 2`: a seed that cuts no vertex is not proposed;
/// `V & 4`: no `see` at all, the next ring is looked at whole ( each square by its box )
template<class TK,int V = 0>
struct ProviderSeedGrid {
    struct Local {
        bool started = false;
        int  k = 0, stop = 0;
        int  r = 0, pos = 8, x0, x1, y0, y1;             ///< the ring, the next square of it; the squares that the cell can still see
        int  side = 4, cur = 0, end = 0;
        int  nl = 0, il = 0;                             ///< ( `V & 1024` ) the seeds of the 3 x 3 squares, nearest first
        int  list[ 48 ];
    };
    const SeedGrid &g;
    SI k0;
    double p0[ 2 ];
    TK q0[ 2 ];
    int cx, cy;

    ProviderSeedGrid( const SeedGrid &g, SI k0, double x, double y ) : g( g ), k0( k0 ), p0{ x, y }, q0{ TK( x ), TK( y ) }, cx( g.col( x ) ), cy( g.row( y ) ) {}

    /// true if the squares of the ring `r` and inside cover every circle ( squared, no root )
    template<class State> bool covered( const State &e, const Local &l ) const {
        if constexpr ( requires { e.bounded; } ) if ( ! e.bounded ) return false;
        const double inf = 1e300;
        const double lx = cx - l.r <= 0 ? -inf : g.x0 + ( cx - l.r ) * g.h, hx = cx + l.r >= g.gx - 1 ? inf : g.x0 + ( cx + l.r + 1 ) * g.h;
        const double ly = cy - l.r <= 0 ? -inf : g.y0 + ( cy - l.r ) * g.h, hy = cy + l.r >= g.gy - 1 ? inf : g.y0 + ( cy + l.r + 1 ) * g.h;
        if constexpr ( requires { e.vx + e.vx; } ) {
            using W = asimd::SimdVec<TK,8>;
            const W u = e.vx - W( q0[ 0 ] ), v = e.vy - W( q0[ 1 ] );
            const W m = asimd::min( asimd::min( e.vx - W( TK( lx ) ), W( TK( hx ) ) - e.vx ), asimd::min( e.vy - W( TK( ly ) ), W( TK( hy ) ) - e.vy ) ) - W( TK( g.slop ) );
            const W r2 = asimd::fma( u, u, v * v ) * W( TK( 1 + 1e-12 ) );
            const unsigned bad = unsigned( asimd::to_bits( asimd::gt( r2, m * m ) ) | asimd::to_bits( asimd::gt( W( TK( 0 ) ), m ) ) );
            return ( bad & ( ( 1u << State::nb ) - 1 ) ) == 0;
        } else {
            for ( int i = 0; i < e.nb; ++i ) {
                const double x = e.vx[ i ], y = e.vy[ i ], u = x - p0[ 0 ], v = y - p0[ 1 ];
                const double m = std::min( std::min( x - lx, hx - x ), std::min( y - ly, hy - y ) ) - g.slop;
                if ( m < 0 || ( u * u + v * v ) * ( 1 + 1e-12 ) > m * m ) return false;
            }
            return true;
        }
    }

    /// the squares met by the circles; `false` if the ring `r` covers them all
    template<class State> bool see( const State &e, Local &l ) const {
        bool bounded = true;
        if constexpr ( requires { e.bounded; } ) bounded = e.bounded;
        l.x0 = 0; l.y0 = 0; l.x1 = g.gx - 1; l.y1 = g.gy - 1;
        if ( bounded ) {
            alignas( 64 ) TK bx[ 8 ], by[ 8 ];
            const TK *vx, *vy;
            if constexpr ( requires { e.vx + e.vx; } ) { e.vx.store_aligned( bx ); e.vy.store_aligned( by ); vx = bx; vy = by; }
            else { vx = e.vx; vy = e.vy; }
            double ax = 1e300, ay = 1e300, zx = -1e300, zy = -1e300;
            for ( int i = 0; i < e.nb; ++i ) {
                const double x = vx[ i ], y = vy[ i ], u = x - p0[ 0 ], v = y - p0[ 1 ], d = std::sqrt( u * u + v * v ) * ( 1 + 1e-12 ) + g.slop;
                ax = std::min( ax, x - d ); zx = std::max( zx, x + d );
                ay = std::min( ay, y - d ); zy = std::max( zy, y + d );
            }
            l.x0 = g.col( ax ); l.x1 = g.col( zx ); l.y0 = g.row( ay ); l.y1 = g.row( zy );
        }
        return l.x0 < cx - l.r || l.x1 > cx + l.r || l.y0 < cy - l.r || l.y1 > cy + l.r;
    }

    template<class State> bool open( const State &e, Local &l, int x, int y ) const {
        const size_t s = g.sq( x, y );
        const int b = g.beg[ s ], f = g.beg[ s + 1 ];
        if ( b == f ) return false;
        Box<TK,2> B;
        B.lo[ 0 ] = TK( g.x0 + x * g.h - g.slop ); B.hi[ 0 ] = TK( g.x0 + ( x + 1 ) * g.h + g.slop );
        B.lo[ 1 ] = TK( g.y0 + y * g.h - g.slop ); B.hi[ 1 ] = TK( g.y0 + ( y + 1 ) * g.h + g.slop );
        if ( ! can_cut<false,TK,2>( e, q0, TK( 0 ), B ) ) return false;
        l.k = b; l.stop = f;
        return true;
    }

    /// ( `V & 512` ) the squares and rings, out of line and the same for every number of vertices
    [[gnu::noinline]] bool slow( const StateMem<TK> &m, Local &l, Plane<TK,2> &p ) { return next_impl( m, l, p ); }

    template<class State> bool next( const State &e, Local &l, Plane<TK,2> &p ) {
        if constexpr ( bool( V & 1024 ) ) {
            if ( ! l.started ) {
                l.started = true;
                float d[ 48 ];
                int nl = 0;
                for ( int y = std::max( 0, cy - 1 ); y <= std::min( g.gy - 1, cy + 1 ); ++y ) {
                    for ( int x = std::max( 0, cx - 1 ); x <= std::min( g.gx - 1, cx + 1 ); ++x ) {
                        const size_t s = g.sq( x, y );
                        for ( int q = g.beg[ s ]; q < g.beg[ s + 1 ] && nl < 48; ++q ) {
                            if ( g.rank[ q ] == k0 ) continue;
                            const double u = g.px[ q ] - p0[ 0 ], v = g.py[ q ] - p0[ 1 ];
                            const float dq = float( u * u + v * v );
                            int i = nl++;                // ( insertion, nearest first )
                            if constexpr ( ! bool( V & 4096 ) ) for ( ; i && d[ i - 1 ] > dq; --i ) { d[ i ] = d[ i - 1 ]; l.list[ i ] = l.list[ i - 1 ]; }
                            d[ i ] = dq; l.list[ i ] = q;
                        }
                    }
                }
                l.nl = nl;
                if ( nl == 48 ) l.nl = 0;                // ( too many: the plain way, from the start )
                else { l.r = 1; l.pos = 8; l.k = l.stop = 0; }
                if ( nl == 48 ) { l.r = 0; l.pos = 8; const size_t s = g.sq( cx, cy ); l.k = g.beg[ s ]; l.stop = g.beg[ s + 1 ]; }
            }
            if ( l.il < l.nl ) {
                const int q = l.list[ l.il++ ];
                const double p1[ 2 ] = { g.px[ q ], g.py[ q ] };
                p = bisector<TK,2>( p0, 0.0, p1, 0.0, g.rank[ q ] );
                return true;
            }
            if constexpr ( bool( V & 2048 ) ) return false;      // ( measures, WRONG cells: no proof )
            if constexpr ( bool( V & 1 ) ) if ( l.r == 1 && l.pos == 8 && l.side == 4 && l.k >= l.stop && covered( e, l ) ) return false;
            return next_impl( e, l, p );
        } else if constexpr ( bool( V & 512 ) ) {
            while ( l.started && l.k < l.stop ) {
                const int q = l.k++;
                if ( g.rank[ q ] == k0 ) continue;
                const double p1[ 2 ] = { g.px[ q ], g.py[ q ] };
                p = bisector<TK,2>( p0, 0.0, p1, 0.0, g.rank[ q ] );
                return true;
            }
            if constexpr ( requires { e.vx + e.vx; } ) {
                alignas( 64 ) TK bx[ 8 ], by[ 8 ];
                e.vx.store_aligned( bx ); e.vy.store_aligned( by );
                return slow( StateMem<TK>{ State::nb, bx, by, nullptr, true }, l, p );
            } else
                return slow( StateMem<TK>{ e.nb, e.vx, e.vy, e.cid, e.bounded }, l, p );
        } else if constexpr ( bool( V & 256 ) ) { const auto t = vor_tsc(); const bool r = next_impl( e, l, p ); vor_cyc[ 3 ] += vor_tsc() - t; ++vor_cyc[ 5 ]; return r; }
        else return next_impl( e, l, p );
    }
    template<class State> bool next_impl( const State &e, Local &l, Plane<TK,2> &p ) {
        if ( ! l.started ) {
            l.started = true;
            ++vor_stat[ 0 ];
            if constexpr ( bool( V & 4 ) ) { l.x0 = 0; l.y0 = 0; l.x1 = g.gx - 1; l.y1 = g.gy - 1; }
            const size_t s = g.sq( cx, cy );
            l.k = g.beg[ s ]; l.stop = g.beg[ s + 1 ];
        }
        for ( ;; ) {
            while ( l.k < l.stop ) {
                const int q = l.k++;
                if ( g.rank[ q ] == k0 ) continue;
                if constexpr ( bool( V & 2 ) ) {
                    Box<TK,2> B;
                    B.lo[ 0 ] = B.hi[ 0 ] = TK( g.px[ q ] ); B.lo[ 1 ] = B.hi[ 1 ] = TK( g.py[ q ] );
                    if ( ! can_cut<false,TK,2>( e, q0, TK( 0 ), B ) ) { ++vor_stat[ 2 ]; continue; }
                }
                const double p1[ 2 ] = { g.px[ q ], g.py[ q ] };
                p = bisector<TK,2>( p0, 0.0, p1, 0.0, g.rank[ q ] );
                return true;
            }
            if constexpr ( bool( V & 24 ) ) {            // ( measures, WRONG cells: the centre and ring 1, then over; `8`: no box tests )
                if ( l.r == 0 ) { l.r = 1; l.pos = 0; }
                if ( l.pos >= 8 ) return false;
                static constexpr signed char ox[ 8 ] = { 1, -1, 0, 0, 1, -1, 1, -1 }, oy[ 8 ] = { 0, 0, 1, -1, 1, 1, -1, -1 };
                const int x = cx + ox[ l.pos ], y = cy + oy[ l.pos ];
                ++l.pos;
                if ( x < 0 || y < 0 || x >= g.gx || y >= g.gy ) continue;
                if constexpr ( bool( V & 8 ) ) { const size_t s = g.sq( x, y ); l.k = g.beg[ s ]; l.stop = g.beg[ s + 1 ]; }
                else open( e, l, x, y );
                continue;
            }
            if ( l.r == 1 && l.pos < 8 ) {               // the first ring: the sides, then the corners
                static constexpr signed char ox[ 8 ] = { 1, -1, 0, 0, 1, -1, 1, -1 }, oy[ 8 ] = { 0, 0, 1, -1, 1, 1, -1, -1 };
                const int x = cx + ox[ l.pos ], y = cy + oy[ l.pos ];
                ++l.pos;
                if ( x >= 0 && y >= 0 && x < g.gx && y < g.gy ) {
                    if constexpr ( bool( V & 64 ) ) { const auto t = vor_tsc(); open( e, l, x, y ); vor_cyc[ 1 ] += vor_tsc() - t; ++vor_cyc[ 4 ]; }
                    else open( e, l, x, y );
                }
                continue;
            }
            if ( l.cur <= l.end && l.side < 4 ) {        // a side of a farther ring
                const int c = l.cur++;
                [[maybe_unused]] const auto t = bool( V & 64 ) ? vor_tsc() : 0;
                if ( l.side < 2 ) open( e, l, c, l.side ? cy + l.r : cy - l.r );
                else              open( e, l, l.side == 3 ? cx + l.r : cx - l.r, c );
                if constexpr ( bool( V & 64 ) ) { vor_cyc[ 2 ] += vor_tsc() - t; ++vor_cyc[ 5 ]; }
                continue;
            }
            if ( l.side < 3 && l.r > 1 ) {
                ++l.side;
                const bool hor = l.side < 2;
                const int f = l.side & 1 ? ( hor ? cy : cx ) + l.r : ( hor ? cy : cx ) - l.r;
                if ( hor ) { l.cur = std::max( l.x0, cx - l.r ); l.end = std::min( l.x1, cx + l.r ); if ( f < l.y0 || f > l.y1 ) l.end = l.cur - 1; }
                else       { l.cur = std::max( l.y0, cy - l.r + 1 ); l.end = std::min( l.y1, cy + l.r - 1 ); if ( f < l.x0 || f > l.x1 ) l.end = l.cur - 1; }
                continue;
            }
            if constexpr ( bool( V & 1 ) ) { if ( l.r && covered( e, l ) ) return false; }
            if constexpr ( ! bool( V & 4 ) ) {
                ++vor_stat[ 3 ];
                [[maybe_unused]] const auto t = bool( V & 64 ) ? vor_tsc() : 0;
                const bool more = see( e, l );
                if constexpr ( bool( V & 64 ) ) vor_cyc[ 0 ] += vor_tsc() - t;
                if ( ! more ) return false;
            }       // the next ring
            else if ( ! l.r ) { l.r = 1; l.pos = 0; continue; }
            else if ( cx - l.r <= 0 && cy - l.r <= 0 && cx + l.r >= g.gx - 1 && cy + l.r >= g.gy - 1 ) return false;
            ++l.r;
            if ( l.r >= 2 ) ++vor_stat[ 1 ];
            if ( l.r == 1 ) l.pos = 0;
            else { l.side = -1; l.cur = 0; l.end = -1; }
        }
    }
};

inline long long walk_stat[ 6 ] = {};                    ///< ( measures, 1 thread ): cells, pops, box tests, refused, leaves opened, seeds proposed
inline unsigned long long walk_cyc[ 3 ] = {};            ///< ( `V & 1` ): cycles in the box tests, in the ordering of the children, in the whole `next`

/// the nodes of the tree, copied compactly: box ( 2 D TK ) then begin, end
template<class TK,int D>
struct CompactTree {
    std::vector<TK> box; std::vector<int> be;
    void build( const auto &tree, SI nn ) {
        box.resize( size_t( nn ) * 2 * D ); be.resize( size_t( nn ) * 2 );
        for ( SI n = 0; n < nn; ++n ) {
            for ( int d = 0; d < D; ++d ) { box[ 2 * D * n + d ] = TK( tree.node_box( n, 0, d ) ); box[ 2 * D * n + D + d ] = TK( tree.node_box( n, 1, d ) ); }
            be[ 2 * n ] = int( tree.node_begin( n ) ); be[ 2 * n + 1 ] = int( tree.node_end( n ) );
        }
    }
};

/// A ( the walk of `ProviderBsp`, no weights, no periodicity, no groups ), copied to be measured. `V & 1`: cycles;
/// `V & 2`: the compact copy of the nodes; `V & 4`: no ordering of the children ( the left one first )
template<class PD,class TK,int V = 0>
struct WalkProbe {
    static constexpr int D = PD::ct_dim;
    struct Local { SI stack[ 64 ]; int top = 0; SI k = 0, stop = 0; bool started = false; unsigned keep = ~0u; };
    const PD &pd; const CompactTree<TK,D> *ct; SI k0, depth = 0; double p0[ D ]; TK q0[ D ];
    WalkProbe( const PD &pd, const CompactTree<TK,D> *ct, SI k0 ) : pd( pd ), ct( ct ), k0( k0 ) {
        const auto p = pd.point( k0 );
        for ( int d = 0; d < D; ++d ) { p0[ d ] = double( p[ d ] ); q0[ d ] = TK( p[ d ] ); }
        for ( SI m = SI( pd.tree.node_begin.shape( 0 ) ); m; m >>= 1 ) ++depth;
    }
    SI beg( SI n ) const { if constexpr ( bool( V & 2 ) ) return ct->be[ 2 * n ]; else return SI( pd.tree.node_begin( n ) ); }
    SI end( SI n ) const { if constexpr ( bool( V & 2 ) ) return ct->be[ 2 * n + 1 ]; else return SI( pd.tree.node_end( n ) ); }
    TK lo( SI n, int d ) const { if constexpr ( bool( V & 2 ) ) return ct->box[ 2 * D * n + d ]; else return TK( pd.tree.node_box( n, 0, d ) ); }
    TK hi( SI n, int d ) const { if constexpr ( bool( V & 2 ) ) return ct->box[ 2 * D * n + D + d ]; else return TK( pd.tree.node_box( n, 1, d ) ); }
    TK proximity( SI n ) const {
        TK r = 0;
        for ( int d = 0; d < D; ++d ) { TK e = lo( n, d ) - q0[ d ]; const TK f = q0[ d ] - hi( n, d ); e = f > e ? f : e; e = e > 0 ? e : TK( 0 ); r += e * e; }
        return r;
    }
    /// ( `V & 8` ) the seeds of the leaf `[ b, f )` that are nearer than the seed to a vertex of the cell, as bits ( bit `31 - ( f - 1 - k )` ):
    /// one SIMD test per seed over the eight vertices, instead of a plane and a pass of the kernel for each refused one
    template<class State> unsigned leaf_mask( const State &e, SI b, SI f ) const {
        if constexpr ( D == 2 && requires { e.vx + e.vx; } ) {
            using W = asimd::SimdVec<TK,8>;
            unsigned keep = 0;
            const unsigned lanes = ( 1u << State::nb ) - 1;
            for ( SI k = std::max( b, f - 32 ); k < f; ++k ) {
                const auto r = pd.point( k );
                const TK dx = TK( r[ 0 ] ) - q0[ 0 ], dy = TK( r[ 1 ] ) - q0[ 1 ];
                const TK off = dx * ( TK( r[ 0 ] ) + q0[ 0 ] ) / 2 + dy * ( TK( r[ 1 ] ) + q0[ 1 ] ) / 2;
                const TK tol = TK( 1e-12 ) * ( std::abs( off ) + std::abs( dx ) + std::abs( dy ) );
                const W sv = asimd::fma( W( dx ), e.vx, W( dy ) * e.vy ) - W( off - tol );
                const unsigned m = unsigned( asimd::to_bits( asimd::gt( sv, W( TK( 0 ) ) ) ) ) & lanes;
                keep |= unsigned( m != 0 ) << ( ( k - ( f - 1 ) + 31 ) & 31 );
            }
            if ( f - b > 32 ) keep = ~0u;                // ( a leaf too large for the bits: all of them )
            return keep;
        } else
            return ~0u;
    }

    template<class State> bool next( const State &e, Local &l, Plane<TK,D> &p ) {
        if constexpr ( bool( V & 1 ) ) { const auto t = vor_tsc(); const bool r = next_impl( e, l, p ); walk_cyc[ 2 ] += vor_tsc() - t; return r; }
        else return next_impl( e, l, p );
    }
    template<class State> bool next_impl( const State &e, Local &l, Plane<TK,D> &p ) {
        if ( ! l.started ) {
            ++walk_stat[ 0 ];
            SI nd = 0, h = depth;
            for ( ; h > 1; --h ) {
                const SI lc = nd + 1, rc = nd + ( SI( 1 ) << ( h - 1 ) );
                if ( k0 < end( lc ) ) { l.stack[ l.top++ ] = ( rc << 6 ) | ( h - 1 ); nd = lc; }
                else                  { l.stack[ l.top++ ] = ( lc << 6 ) | ( h - 1 ); nd = rc; }
            }
            l.k = beg( nd ); l.stop = end( nd ); ++walk_stat[ 4 ];
            l.keep = ~0u;                                // ( its own leaf: the cell is still the domain )
            l.started = true;
        }
        for ( ;; ) {
            while ( l.k < l.stop ) {
                const SI k = l.k++;
                if ( k == k0 ) continue;
                if constexpr ( bool( V & 8 ) ) if ( ! ( ( l.keep >> ( ( k - ( l.stop - 1 ) + 31 ) & 31 ) ) & 1u ) ) continue;
                ++walk_stat[ 5 ];
                const auto r = pd.point( k );
                double p1[ D ];
                for ( int d = 0; d < D; ++d ) p1[ d ] = double( r[ d ] );
                p = bisector<TK,D>( p0, 0.0, p1, 0.0, int( k ) );
                return true;
            }
            if ( l.top == 0 ) return false;
            ++walk_stat[ 1 ];
            const SI en = l.stack[ --l.top ], n = en >> 6, h = en & 63, b = beg( n ), f = end( n );
            if ( b >= f ) continue;
            ++walk_stat[ 2 ];
            [[maybe_unused]] const auto t0 = bool( V & 1 ) ? vor_tsc() : 0;
            Box<TK,D> B;
            for ( int d = 0; d < D; ++d ) { B.lo[ d ] = lo( n, d ); B.hi[ d ] = hi( n, d ); B.a[ d ] = 0; }
            B.b = 0;
            const bool cut = can_cut<false,TK,D>( e, q0, TK( 0 ), B );
            if constexpr ( bool( V & 1 ) ) walk_cyc[ 0 ] += vor_tsc() - t0;
            if ( ! cut ) { ++walk_stat[ 3 ]; continue; }
            if ( h <= 1 ) { l.k = b; l.stop = f; ++walk_stat[ 4 ]; if constexpr ( bool( V & 8 ) ) l.keep = leaf_mask( e, b, f ); continue; }
            const SI lc = n + 1, rc = n + ( SI( 1 ) << ( h - 1 ) ), hc = h - 1;
            [[maybe_unused]] const auto t1 = bool( V & 1 ) ? vor_tsc() : 0;
            const bool left_first = bool( V & 4 ) ? true : proximity( lc ) <= proximity( rc );
            if constexpr ( bool( V & 1 ) ) walk_cyc[ 1 ] += vor_tsc() - t1;
            if ( left_first ) { l.stack[ l.top++ ] = ( rc << 6 ) | hc; l.stack[ l.top++ ] = ( lc << 6 ) | hc; }
            else              { l.stack[ l.top++ ] = ( lc << 6 ) | hc; l.stack[ l.top++ ] = ( rc << 6 ) | hc; }
        }
    }
};

/// the planes proposed, recorded ( `ids` )
template<class F>
struct RecordPlanes {
    using Local = LocalOf<F>;
    F f;
    std::vector<int> &ids;
    template<class State,class P> bool next( const State &e, Local &l, P &p ) { const bool r = f.next( e, l, p ); if ( r ) ids.push_back( p.id ); return r; }
};

/// the planes proposed, counted
template<class F>
struct CountPlanes {
    using Local = LocalOf<F>;
    F f;
    long long &c;
    template<class State,class P> bool next( const State &e, Local &l, P &p ) { const bool r = f.next( e, l, p ); c += r; return r; }
};

} // namespace sdotplan
} // namespace sdot
