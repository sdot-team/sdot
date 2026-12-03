#pragma once

// =====================================================================================
// THE SHAPE OF THE ZONES of the rings' proof ( `Zones2D.h`, `Zones3D.h` ): boxes that tile the box of `F`.
//
// A regular grid of squares ( `D = 3`: cubes ), each of them a zone, or the root of a tree that halves it along every axis while
// what it holds is more than a zone should ( `SDOT_RINGS_ZONES` ):
//   0: the grid alone, `n / per_zone` squares ( as before );
//   1: the DENSITY: a box is halved while its mass is more than `2 per_zone` cells' worth ( the mass of the density over the box, by its own integrals );
//   2: the SEEDS: halved while it holds more than `2 per_zone` of them;
//   3: the CELLS of the last sweep: as 2, with the middles of the cells ( the first sweep: the seeds ). Made again at each sweep.
// Whatever the boxes, the proof is the same: true cells tile any of them. The boxes only say how much there is to sum, and where.
// =====================================================================================

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace sdot {
namespace sdotplan {

/// the `facet` given to the cell code for a mass alone ( the mass of the density in a zone, `SDOT_RINGS_ZONES` 1 )
struct MassOnly { template<class... A> void operator()( A&&... ) const {} };

template<int D>
struct ZoneTree {
    static constexpr int K = 1 << D, DEPTH = 24;
    int G[ D ], NG = 1, NZ = 1;                          ///< the grid of squares; the zones
    double lo[ D ], hi[ D ];                             ///< the box of `F`
    bool tree = false;                                   ///< `false`: zone `g` = square `g`
    std::vector<int> sq;                                 ///< per square: a node ( `>= 0` ) or a zone ( `-1 - z` )
    std::vector<int> kid;                                ///< `K` per node, the same code; child `q`: bit `a` of `q` set = the upper half along axis `a`
    std::vector<double> zr;                              ///< per zone: `lo[ D ], hi[ D ]`, absolute
    std::vector<unsigned char> zd;                       ///< per zone: its depth under its square

    static int env( const char *name, int v ) { const char *e = std::getenv( name ); return e ? std::atoi( e ) : v; }
    static double clk() { return std::chrono::duration<double>( std::chrono::steady_clock::now().time_since_epoch() ).count(); }
    double prof[ 8 ] = {};                               ///< ( `SDOT_RINGS_ZPROF`: where the time of the last `build_points` went: squares, counts, scatter, tree )

    double edge( int a, int i ) const { return i <= 0 ? lo[ a ] : i >= G[ a ] ? hi[ a ] : lo[ a ] + ( hi[ a ] - lo[ a ] ) * i / G[ a ]; }
    /// the index along `a` of a value ( monotone, outside of the box as well )
    int at( int a, double v ) const { const double x = ( v - lo[ a ] ) / ( hi[ a ] - lo[ a ] ) * G[ a ]; return x > 0 ? std::min( int( std::min( x, 1e9 ) ), G[ a ] - 1 ) : 0; }
    int square_of( const int *c ) const { int g = 0; for ( int a = D - 1; a >= 0; --a ) g = g * G[ a ] + c[ a ]; return g; }
    void square_box( int g, double *l, double *h ) const { for ( int a = 0; a < D; ++a ) { const int c = g % G[ a ]; g /= G[ a ]; l[ a ] = edge( a, c ); h[ a ] = edge( a, c + 1 ); } }
    static void half( int q, double *l, double *h ) { for ( int a = 0; a < D; ++a ) { const double m = ( l[ a ] + h[ a ] ) / 2; if ( q >> a & 1 ) l[ a ] = m; else h[ a ] = m; } }

    /// the zone of a point ( in the box or not )
    int locate( const double *p ) const {
        int c[ D ];
        for ( int a = 0; a < D; ++a ) c[ a ] = at( a, p[ a ] );
        const int g = square_of( c );
        if ( ! tree ) return g;
        int v = sq[ g ];
        if ( v < 0 ) return -1 - v;
        double l[ D ], h[ D ];
        square_box( g, l, h );
        while ( v >= 0 ) {
            int q = 0;
            for ( int a = 0; a < D; ++a ) { const double m = ( l[ a ] + h[ a ] ) / 2; if ( p[ a ] >= m ) { q |= 1 << a; l[ a ] = m; } else h[ a ] = m; }
            v = kid[ K * size_t( v ) + q ];
        }
        return -1 - v;
    }

    /// the squares, as many as `n / ( per_zone * top )`, on the box `l, h`
    void grid( const double *l, const double *h, double n, double per_zone, double top, double measure ) {
        double v = 1;
        for ( int a = 0; a < D; ++a ) { lo[ a ] = l[ a ]; hi[ a ] = h[ a ]; }
        const double s = std::pow( std::max( n / ( per_zone * top ), 1.0 ) / measure, 1.0 / D );
        NG = 1;
        for ( int a = 0; a < D; ++a ) { G[ a ] = std::max( 1, int( std::lround( s * ( hi[ a ] - lo[ a ] ) ) ) ); NG *= G[ a ]; v *= hi[ a ] - lo[ a ]; }
        tree = false; NZ = NG; sq.clear(); kid.clear(); zd.assign( NZ, 0 );
        zr.resize( size_t( NZ ) * 2 * D );
        for ( int g = 0; g < NG; ++g ) square_box( g, &zr[ 2 * D * size_t( g ) ], &zr[ 2 * D * size_t( g ) + D ] );
    }

    /// the tree under each square: `split( tid, l, h, depth, ctx, kids )` says whether to halve the box `l, h` of context `ctx`, and gives the
    /// contexts of the children. `root( tid, g )`: the context of square `g`. `par( f )`: `f( tid )` on `nt` threads
    template<class Ctx,class Par,class Root,class Split>
    void build( int nt, Par &&par, Root &&root, Split &&split, long long budget ) {
        struct Out { std::vector<int> kid, sq; std::vector<double> zr; std::vector<unsigned char> zd; };
        const int CH = std::max( 1, std::min( NG, 16 * nt ) );
        std::vector<Out> out( CH );
        std::atomic<int> next{ 0 };
        std::atomic<long long> left{ budget };          // ( nodes: a density that does not thin out under the halving stops there )
        par( [&]( int tid ) {
            for ( ;; ) {
                const int c = next.fetch_add( 1 );
                if ( c >= CH ) break;
                Out &o = out[ c ];
                const int gb = int( ( long long )( c ) * NG / CH ), ge = int( ( long long )( c + 1 ) * NG / CH );
                for ( int g = gb; g < ge; ++g ) {
                    double l[ D ], h[ D ];
                    square_box( g, l, h );
                    auto rec = [&]( auto &&self, const double *l, const double *h, int depth, const Ctx &x ) -> int {
                        Ctx ks[ K ];
                        if ( depth < DEPTH && left.load( std::memory_order_relaxed ) > 0 && split( tid, l, h, depth, x, ks ) ) {
                            left.fetch_sub( 1, std::memory_order_relaxed );
                            const int v = int( o.kid.size() / K );
                            o.kid.resize( o.kid.size() + K );
                            for ( int q = 0; q < K; ++q ) {
                                double cl[ D ], ch[ D ];
                                for ( int a = 0; a < D; ++a ) { cl[ a ] = l[ a ]; ch[ a ] = h[ a ]; }
                                half( q, cl, ch );
                                const int r = self( self, cl, ch, depth + 1, ks[ q ] );
                                o.kid[ K * size_t( v ) + q ] = r;
                            }
                            return v;
                        }
                        const int z = int( o.zd.size() );
                        for ( int a = 0; a < D; ++a ) o.zr.push_back( l[ a ] );
                        for ( int a = 0; a < D; ++a ) o.zr.push_back( h[ a ] );
                        o.zd.push_back( depth );
                        return -1 - z;
                    };
                    o.sq.push_back( rec( rec, l, h, 0, root( tid, g ) ) );
                }
            }
        } );
        std::vector<int> nof( CH + 1, 0 ), zof( CH + 1, 0 );
        for ( int c = 0; c < CH; ++c ) { nof[ c + 1 ] = nof[ c ] + int( out[ c ].kid.size() / K ); zof[ c + 1 ] = zof[ c ] + int( out[ c ].zd.size() ); }
        NZ = zof[ CH ];
        tree = nof[ CH ] > 0;
        kid.resize( size_t( nof[ CH ] ) * K ); sq.resize( NG ); zr.resize( size_t( NZ ) * 2 * D ); zd.resize( NZ );
        for ( int c = 0; c < CH; ++c ) {               // ( the zones in the order of the squares )
            const Out &o = out[ c ];
            auto map = [&]( int v ) { return v >= 0 ? v + nof[ c ] : -1 - ( -1 - v + zof[ c ] ); };
            const int gb = int( ( long long )( c ) * NG / CH );
            for ( size_t k = 0; k < o.sq.size(); ++k ) sq[ gb + k ] = map( o.sq[ k ] );
            for ( size_t k = 0; k < o.kid.size(); ++k ) kid[ K * size_t( nof[ c ] ) + k ] = map( o.kid[ k ] );
            std::copy( o.zr.begin(), o.zr.end(), zr.begin() + 2 * D * size_t( zof[ c ] ) );
            std::copy( o.zd.begin(), o.zd.end(), zd.begin() + zof[ c ] );
        }
        if ( ! tree ) sq.clear();
    }

    /// halved while it holds more than `2 per_zone` points ( `coord( i, a )` ); `idx`: scratch
    template<class Par,class Coord>
    void build_points( int nt, Par &&par, long long n, Coord &&coord, double per_zone, std::vector<std::uint32_t> &idx ) {
        double tp = clk();
        auto lap = [&]( int k ) { const double t = clk(); prof[ k ] = t - tp; tp = t; };
        std::vector<long long> off( NG + 1, 0 );       // ( the points by square: a counting sort )
        std::vector<int> where( n );
        par( [&]( int tid ) {
            const long long b = n * tid / nt, e = n * ( tid + 1 ) / nt;
            for ( long long i = b; i < e; ++i ) { int c[ D ]; for ( int a = 0; a < D; ++a ) c[ a ] = at( a, coord( i, a ) ); where[ i ] = square_of( c ); }
        } );
        lap( 0 );
        std::vector<long long> cnt( size_t( nt ) * NG, 0 );   // ( per thread and square, then where each thread writes )
        par( [&]( int tid ) {
            const long long b = n * tid / nt, e = n * ( tid + 1 ) / nt;
            long long *c = &cnt[ size_t( tid ) * NG ];
            for ( long long i = b; i < e; ++i ) ++c[ where[ i ] ];
        } );
        long long acc = 0;
        for ( int g = 0; g < NG; ++g ) { off[ g ] = acc; for ( int t = 0; t < nt; ++t ) { const long long c = cnt[ size_t( t ) * NG + g ]; cnt[ size_t( t ) * NG + g ] = acc; acc += c; } }
        off[ NG ] = acc;
        lap( 1 );
        idx.resize( n );
        par( [&]( int tid ) {
            const long long b = n * tid / nt, e = n * ( tid + 1 ) / nt;
            long long *c = &cnt[ size_t( tid ) * NG ];
            for ( long long i = b; i < e; ++i ) idx[ c[ where[ i ] ]++ ] = std::uint32_t( i );
        } );
        std::vector<int>().swap( where );
        lap( 2 );
        struct R { long long b, e; };
        const double most = 2 * per_zone;
        build<R>( nt, par, [&]( int, int g ) { return R{ off[ g ], off[ g + 1 ] }; }, [&]( int, const double *l, const double *h, int, const R &r, R *ks ) {
            if ( double( r.e - r.b ) <= most ) return false;
            double m[ D ];
            for ( int a = 0; a < D; ++a ) m[ a ] = ( l[ a ] + h[ a ] ) / 2;
            std::uint32_t *p = idx.data();
            // ( axis D - 1 first: the ranges come in the order of `q` )
            R cur[ K ]; int nc = 1; cur[ 0 ] = r;
            for ( int a = D - 1; a >= 0; --a ) {
                R nx[ K ];
                for ( int k = 0; k < nc; ++k ) {
                    std::uint32_t *s = std::partition( p + cur[ k ].b, p + cur[ k ].e, [&]( std::uint32_t i ) { return ! ( coord( i, a ) >= m[ a ] ); } );
                    nx[ 2 * k ] = R{ cur[ k ].b, s - p }; nx[ 2 * k + 1 ] = R{ s - p, cur[ k ].e };
                }
                nc *= 2;
                for ( int k = 0; k < nc; ++k ) cur[ k ] = nx[ k ];
            }
            for ( int q = 0; q < K; ++q ) ks[ q ] = cur[ q ];   // ( bit `a` of the index: the side along axis `a` )
            return true;
        }, 1 << 30 );
        lap( 3 );
    }

    /// halved while `weight( tid, l, h )` ( cells expected in the box ) is more than `2 per_zone`
    template<class Par,class Weight>
    void build_weights( int nt, Par &&par, Weight &&weight, double per_zone, int depth_max, long long top_ratio = 16 ) {
        struct W { double w; };
        const double most = 2 * per_zone;
        build<W>( nt, par, [&]( int tid, int g ) { double l[ D ], h[ D ]; square_box( g, l, h ); return W{ weight( tid, l, h ) }; },
                  [&]( int tid, const double *l, const double *h, int depth, const W &x, W *ks ) {
            if ( ! ( x.w > most ) || depth >= depth_max ) return false;
            for ( int q = 0; q < K; ++q ) {
                double cl[ D ], ch[ D ];
                for ( int a = 0; a < D; ++a ) { cl[ a ] = l[ a ]; ch[ a ] = h[ a ]; }
                half( q, cl, ch );
                ks[ q ].w = weight( tid, cl, ch );
            }
            return true;
        }, 4 * ( long long )( NG + 1 ) * top_ratio );
    }

    /// the zones whose box meets `[ bl, bh ]` ( relative to `o` ), in the squares `ca ... cb` that cover it:
    /// `f( z, l, h, first, last )`, `first`, `last`: masks of the axes on which the zone starts the first square / ends the last one of the range
    template<class F> void leaves( const int *ca, const int *cb, const double *o, const double *bl, const double *bh, F &&f ) const {
        int c[ D ];
        for ( int a = 0; a < D; ++a ) c[ a ] = ca[ a ];
        for ( ;; ) {
            const int g = square_of( c );
            double l[ D ], h[ D ];
            square_box( g, l, h );
            int fm = 0, lm = 0;
            for ( int a = 0; a < D; ++a ) { fm |= ( c[ a ] == ca[ a ] ) << a; lm |= ( c[ a ] == cb[ a ] ) << a; }
            if ( ! tree || sq[ g ] < 0 ) f( tree ? -1 - sq[ g ] : g, l, h, fm, lm );
            else {
                auto rec = [&]( auto &&self, int v, const double *l, const double *h, int fm, int lm ) -> void {
                    if ( v < 0 ) { f( -1 - v, l, h, fm, lm ); return; }
                    for ( int q = 0; q < K; ++q ) {
                        double cl[ D ], ch[ D ];
                        int cf = 0, cm = 0;
                        bool in = true;
                        for ( int a = 0; a < D && in; ++a ) {
                            const double m = ( l[ a ] + h[ a ] ) / 2;
                            const bool up = q >> a & 1;
                            cl[ a ] = up ? m : l[ a ]; ch[ a ] = up ? h[ a ] : m;
                            cf |= ( ! up && ( fm >> a & 1 ) ) << a; cm |= ( up && ( lm >> a & 1 ) ) << a;
                            in = ( ( cf >> a & 1 ) || cl[ a ] - o[ a ] < bh[ a ] ) && ( ( cm >> a & 1 ) || ch[ a ] - o[ a ] > bl[ a ] );
                        }
                        if ( in ) self( self, kid[ K * size_t( v ) + q ], cl, ch, cf, cm );
                    }
                };
                rec( rec, sq[ g ], l, h, fm, lm );
            }
            int a = 0;
            for ( ; a < D; ++a ) { if ( c[ a ] < cb[ a ] ) { ++c[ a ]; break; } c[ a ] = ca[ a ]; }
            if ( a == D ) return;
        }
    }
};

} // namespace sdotplan
} // namespace sdot
