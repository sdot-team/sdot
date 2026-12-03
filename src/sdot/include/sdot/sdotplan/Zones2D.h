#pragma once

// =====================================================================================
// THE PROOF of a diagram made from a guess ( `Rings2D.h` ): ZONES WHOSE AREAS ADD UP.
//
// A cell cut by fewer planes CONTAINS the true cell. The true cells and their images tile the plane, so in a zone `z` the areas of
// the pieces `g( S_i ) n z`, over the cells and the images, sum to at least the area of `z` -- and to exactly it if and only if each of these
// pieces is the true one. Nothing is said by the facets: two families of cells may each tile the domain, all their facets in order.
//
// The zones are boxes that tile a piece `F` of the domain whose images do not overlap: the points that are closer to a
// fixed point `p` than to any image of `p` ( without group: the domain itself ). Nothing else is asked of the group: no lattice, no support. The
// same code whatever it is. The boxes: a regular grid, or a tree under it that follows the density, the seeds or the cells ( `ZoneTree.h` ).
//
// The sum proves something only if the true cells do fill the zone, inside the start cell. A wall of it that a cell touches may hide something:
// the zones an image of which is beyond this wall are `open`, and prove nothing in this sweep; a cell of an open zone, or with a piece that no
// image brings into `F`, goes to the walk of the tree. Nothing of the seeds defines a zone, nor says which cells are in it.
// =====================================================================================

#include "../ZoneCertificate.h"
#include "Images.h"
#include "ZoneTree.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <utility>
#include <vector>

namespace sdot {
namespace sdotplan {

template<bool PER>
struct Zones2D {
    static constexpr int FM = 64;                        ///< walls of `F`, at most
    /// what a thread has put in the zones: areas, the squares of their errors ( independent; a tolerance too small only costs walks ), and which cell in which zone ( the zones of a cell follow each other )
    struct Th {
        std::vector<double> E, T, rx, ry, ox, oy;
        std::vector<int> pc, pz;
        std::vector<long long> loose;                    ///< the cells that the zones cannot prove
        std::uint64_t hit = 0;                           ///< the walls of the start cell that a cell touches
        bool enrol = false;
        bool list = true;                                ///< `pc, pz` kept ( not when only the sums are asked )
        std::vector<double> box;                         ///< the box of the cells of each zone, `lo... hi...`
        std::vector<std::pair<int,int>> en;              ///< `( zone, cell and image )`
        void reset( int nz ) {
            E.assign( nz, 0 ); T.assign( nz, 0 ); pc.clear(); pz.clear(); loose.clear(); en.clear(); hit = 0;
            if ( enrol ) { box.resize( size_t( nz ) * 4 ); for ( int k = 0; k < nz * 4; ++k ) box[ k ] = k % 4 < 2 ? 1e300 : -1e300; }
        }
    };

    const Images<2,PER> *img = nullptr;
    const double *X = nullptr, *Y = nullptr;             ///< ( the origins of the polygons, nothing else )
    float *MX = nullptr, *MY = nullptr;                  ///< where the middles of the cells go ( `mode` 3 ), or nothing
    ZoneTree<2> tree;                                    ///< the boxes
    int mode = 0;                                        ///< `SDOT_RINGS_ZONES`, see `ZoneTree.h`
    int nf = 0, nd = 0, GX = 1, GY = 1, NG = 1, NZ = 1;  ///< `GX x GY = NG` squares ( to look for things ), `NZ` zones
    double fnx[ FM ], fny[ FM ], fb[ FM ];               ///< the walls of `F` ( unit normals )
    double x0, y0, x1, y1, hs = 1, size = 1;             ///< the box of `F`
    double af = 0, per_zone = 128;
    long long n = 0;
    std::vector<double> fx, fy;                          ///< `F`
    bool fbox = false;                                   ///< `F` is its box
    std::vector<double> za;                              ///< the areas of the zones
    std::vector<std::uint64_t> beyond;                   ///< the walls of the start cell beyond which the zone has an image
    std::uint64_t hit = 0;                               ///< those that a cell touches
    std::vector<unsigned char> open;
    int nb_open = 0;
    int in_a_row = 0;                                    ///< sweeps with most of the zones open
    bool ok = false;

    double gridx( int i ) const { return tree.edge( 0, i ); }
    double gridy( int i ) const { return tree.edge( 1, i ); }

    /// half-plane cut of a small polygon
    static void cut( std::vector<double> &x, std::vector<double> &y, double nx, double ny, double b ) {
        const int m = int( x.size() );
        std::vector<double> u, v;
        for ( int e = 0; e < m; ++e ) {
            const int f = e + 1 == m ? 0 : e + 1;
            const double s = nx * x[ e ] + ny * y[ e ] - b, t = nx * x[ f ] + ny * y[ f ] - b;
            if ( s <= 0 ) { u.push_back( x[ e ] ); v.push_back( y[ e ] ); }
            if ( ( s < 0 && t > 0 ) || ( s > 0 && t < 0 ) ) { const double a = s / ( s - t ); u.push_back( x[ e ] + a * ( x[ f ] - x[ e ] ) ); v.push_back( y[ e ] + a * ( y[ f ] - y[ e ] ) ); }
        }
        x.swap( u ); y.swap( v );
    }
    static double area( const double *x, const double *y, int m ) {
        double a = 0;
        for ( int e = 0; e < m; ++e ) { const int f = e + 1 == m ? 0 : e + 1; a += x[ e ] * y[ f ] - y[ e ] * x[ f ]; }
        return a / 2;
    }

    /// `dx, dy`: the start cell, a convex polygon. `mass( tid, x, y, nv )`: of the density in a polygon ( `mode` 1 ); `par( f )`: `f( tid )` on `nt` threads
    template<class Par,class Mass>
    void setup( long long n_, const Images<2,PER> &img_, const double *X_, const double *Y_, const double *dx, const double *dy, int ne, double per_zone_, int mode_, int nt, Par &&par, Mass &&mass ) {
        img = &img_; X = X_; Y = Y_; ok = false; in_a_row = 0; n = n_; per_zone = per_zone_; mode = mode_;
        std::vector<double> px( dx, dx + ne ), py( dy, dy + ne );
        double bx0 = 1e300, bx1 = -1e300, by0 = 1e300, by1 = -1e300;
        nf = 0;
        for ( int e = 0; e < ne; ++e ) { bx0 = std::min( bx0, dx[ e ] ); bx1 = std::max( bx1, dx[ e ] ); by0 = std::min( by0, dy[ e ] ); by1 = std::max( by1, dy[ e ] ); }
        size = bx1 - bx0 + by1 - by0;
        for ( int e = 0; e < ne; ++e ) {
            const int f = e + 1 == ne ? 0 : e + 1;
            const double ex = dx[ f ] - dx[ e ], ey = dy[ f ] - dy[ e ], l = std::sqrt( ex * ex + ey * ey );
            if ( nf == FM ) return;
            fnx[ nf ] = ey / l; fny[ nf ] = - ex / l; fb[ nf ] = fnx[ nf ] * dx[ e ] + fny[ nf ] * dy[ e ]; ++nf;
        }
        nd = nf;                               // ( the first ones: the walls of the start cell )
        if constexpr ( PER ) {                           // the points closer to `p` than to its images ( `p`: kept by no element of the group )
            const double p[ 2 ] = { ( bx0 + bx1 ) / 2 + 0.01319 * ( bx1 - bx0 ), ( by0 + by1 ) / 2 + 0.00737 * ( by1 - by0 ) };
            for ( int t = 1; t < img->nI; ++t ) {
                double q[ 2 ]; img->point( t, p, q );
                const double ex = q[ 0 ] - p[ 0 ], ey = q[ 1 ] - p[ 1 ], l = std::sqrt( ex * ex + ey * ey );
                if ( ! ( l > 1e-6 * size ) ) return;
                const double nx = ex / l, ny = ey / l, b = nx * ( p[ 0 ] + ex / 2 ) + ny * ( p[ 1 ] + ey / 2 );
                bool cuts = false;
                for ( size_t e = 0; e < px.size(); ++e ) cuts |= nx * px[ e ] + ny * py[ e ] > b;
                if ( ! cuts ) continue;
                if ( nf == FM ) return;
                cut( px, py, nx, ny, b );
                fnx[ nf ] = nx; fny[ nf ] = ny; fb[ nf ] = b; ++nf;
            }
        }
        if ( px.size() < 3 ) return;
        x0 = y0 = 1e300; x1 = y1 = -1e300;
        for ( size_t e = 0; e < px.size(); ++e ) { x0 = std::min( x0, px[ e ] ); x1 = std::max( x1, px[ e ] ); y0 = std::min( y0, py[ e ] ); y1 = std::max( y1, py[ e ] ); }
        af = area( px.data(), py.data(), int( px.size() ) );
        hs = std::sqrt( af / double( n ) );
        fbox = px.size() == 4;
        for ( size_t e = 0; e < px.size(); ++e ) fbox &= ( px[ e ] == x0 || px[ e ] == x1 ) && ( py[ e ] == y0 || py[ e ] == y1 );
        fx = px; fy = py;
        make( nt, par, mass, nullptr, nullptr );
        ok = true;
    }

    /// the box `l, h` in `F`, relative to `l`
    void in_F( const double *l, const double *h, std::vector<double> &qx, std::vector<double> &qy ) const {
        qx = { 0, h[ 0 ] - l[ 0 ], h[ 0 ] - l[ 0 ], 0 }; qy = { 0, 0, h[ 1 ] - l[ 1 ], h[ 1 ] - l[ 1 ] };
        if ( ! fbox ) for ( int e = 0; e < nf && qx.size() >= 3; ++e ) cut( qx, qy, fnx[ e ], fny[ e ], fb[ e ] - fnx[ e ] * l[ 0 ] - fny[ e ] * l[ 1 ] );
    }
    /// the boxes, their areas, where their images go. `mx, my`: the middles of the cells ( `mode` 3; nothing: the seeds )
    template<class Par,class Mass>
    void make( int nt, Par &&par, Mass &&mass, const float *mx, const float *my ) {
        const double l[ 2 ] = { x0, y0 }, h[ 2 ] = { x1, y1 };
        const double top = mode ? std::max( 1, ZoneTree<2>::env( "SDOT_RINGS_ZTOP", 4 ) ) : 1;
        tree.grid( l, h, double( n ), per_zone, top, af );
        if ( mode == 1 ) {                               // the mass of the density over each box, in cells
            std::vector<double> qx, qy;
            const double fm = mass( 0, fx.data(), fy.data(), int( fx.size() ) );
            if ( fm > 0 ) {
                const double sc = double( n ) / fm;
                tree.build_weights( nt, par, [&]( int tid, const double *l, const double *h ) {
                    thread_local std::vector<double> qx, qy;
                    in_F( l, h, qx, qy );
                    if ( qx.size() < 3 ) return 0.0;
                    for ( size_t e = 0; e < qx.size(); ++e ) { qx[ e ] += l[ 0 ]; qy[ e ] += l[ 1 ]; }
                    return mass( tid, qx.data(), qy.data(), int( qx.size() ) ) * sc;
                }, per_zone, ZoneTree<2>::env( "SDOT_RINGS_ZDEPTH", 16 ) );
            }
        } else if ( mode >= 2 ) {
            std::vector<std::uint32_t> idx;
            if ( mx ) tree.build_points( nt, par, n, [&]( long long i, int a ) { return double( a ? my[ i ] : mx[ i ] ); }, per_zone, idx );
            else      tree.build_points( nt, par, n, [&]( long long i, int a ) { return a ? Y[ i ] : X[ i ]; }, per_zone, idx );
        }
        const double t_tree = ZoneTree<2>::clk();
        GX = tree.G[ 0 ]; GY = tree.G[ 1 ]; NG = tree.NG; NZ = tree.NZ;
        za.assign( NZ, 0 ); open.assign( NZ, 0 ); beyond.assign( NZ, 0 ); nb_open = 0; hit = 0;
        par( [&]( int tid ) {
            std::vector<double> qx, qy;
            const int b = int( ( long long )( tid ) * NZ / nt ), e = int( ( long long )( tid + 1 ) * NZ / nt );
            for ( int z = b; z < e; ++z ) {
                const double *bl = &tree.zr[ 4 * size_t( z ) ], *bh = bl + 2, xa = bl[ 0 ], ya = bl[ 1 ];
                in_F( bl, bh, qx, qy );
                if ( qx.size() < 3 ) continue;
                za[ z ] = fbox ? ( bh[ 0 ] - xa ) * ( bh[ 1 ] - ya ) : area( qx.data(), qy.data(), int( qx.size() ) );
                if constexpr ( PER )
                    for ( int t = 0; t < img->nI; ++t )
                        for ( size_t e = 0; e < qx.size(); ++e ) {
                            const double a[ 2 ] = { qx[ e ] + xa, qy[ e ] + ya }; double u[ 2 ];
                            img->point( t, a, u );
                            for ( int w = 0; w < nd; ++w ) if ( fnx[ w ] * u[ 0 ] + fny[ w ] * u[ 1 ] > fb[ w ] + 1e-9 * size ) beyond[ z ] |= std::uint64_t( 1 ) << w;
                        }
            }
        } );
        if ( std::getenv( "SDOT_RINGS_ZPROF" ) ) std::fprintf( stderr, "ZPROF n %lld nz %d ns/cell squares %.1f counts %.1f scatter %.1f tree %.1f zones %.1f\n", n, NZ, tree.prof[ 0 ] * 1e9 / n, tree.prof[ 1 ] * 1e9 / n, tree.prof[ 2 ] * 1e9 / n, tree.prof[ 3 ] * 1e9 / n, ( ZoneTree<2>::clk() - t_tree ) * 1e9 / n );
    }
    int mark_open() {
        nb_open = 0;
        if constexpr ( PER ) for ( int z = 0; z < NZ; ++z ) nb_open += open[ z ] = ( beyond[ z ] & hit ) != 0;
        in_a_row = 2 * nb_open > NZ ? in_a_row + 1 : 0;
        if ( in_a_row == 4 ) ok = false;                 // ( the walk from now on )
        return nb_open;
    }
    /// the column, the row of a point ( monotone, outside of the box as well: two intervals that meet have an index in common )
    static int at( double v, double lo, double hi, int G ) { const double x = ( v - lo ) / ( hi - lo ) * G; return x > 0 ? std::min( int( std::min( x, 1e9 ) ), G - 1 ) : 0; }
    int column( double x ) const { return at( x, x0, x1, GX ); }
    int row( double y ) const { return at( y, y0, y1, GY ); }
    /// the cell goes to the zone of its middle `( mx, my )`, whose box grows ( absolute coordinates, as the bounds of all of the cell )
    void enrol( Th &t, long long i, int g, double mx, double my, double xa, double xb, double ya, double yb ) const {
        const double p[ 2 ] = { mx, my };
        const int z = tree.locate( p );
        double *b = &t.box[ 4 * size_t( z ) ];
        const double e = 1e-13 * ( std::fabs( mx ) + std::fabs( my ) + size );
        b[ 0 ] = std::min( b[ 0 ], xa - e ); b[ 1 ] = std::min( b[ 1 ], ya - e ); b[ 2 ] = std::max( b[ 2 ], xb + e ); b[ 3 ] = std::max( b[ 3 ], yb + e );
        t.en.push_back( { z, int( i + ( long long )( g ) * img->n ) } );
    }

    /// the polygon `px, py` around `( cx0, cy0 )`, inside `F`, in the grid. 
    void split( Th &t, long long i, double X0, double Y0, const double *px, const double *py, int nv, double ar, double xa, double xb, double ya, double yb, double tol ) const {
        const double sx = GX / ( x1 - x0 ), sy = GY / ( y1 - y0 );
        auto cl = []( double v, int G ) { return std::min( std::max( int( v ), 0 ), G - 1 ); };
        const int ia = cl( ( xa + X0 - x0 ) * sx, GX ), ib = cl( ( xb + X0 - x0 ) * sx, GX ), ja = cl( ( ya + Y0 - y0 ) * sy, GY ), jb = cl( ( yb + Y0 - y0 ) * sy, GY );
        auto add = [&]( int z, double a ) {
            if ( ! ( a > 0 ) ) return;
            t.E[ z ] += a; t.T[ z ] += tol * tol;
            if ( t.list ) { t.pc.push_back( int( i ) ); t.pz.push_back( z ); }
        };
        if ( ia == ib && ja == jb && ( ! tree.tree || tree.sq[ ja * GX + ia ] < 0 ) ) { add( tree.tree ? -1 - tree.sq[ ja * GX + ia ] : ja * GX + ia, ar ); return; }
        double kx[ 16 ], ky[ 16 ], kv[ 16 ]; int nk = 0;
        auto F = [&]( double gx_, double gy_, bool ix, bool iy ) -> double {   // ( `ix`: the line is at or past the box's end )
            double u = gx_ - X0, v = gy_ - Y0;
            if ( u <= xa || v <= ya ) return 0;
            const bool cx = ! ix && u < xb, cy = ! iy && v < yb;
            if ( ! cx && ! cy ) return ar;
            if ( ! cx ) u = 1e300;
            if ( ! cy ) v = 1e300;
            for ( int k = 0; k < nk; ++k ) if ( kx[ k ] == u && ky[ k ] == v ) return kv[ k ];
            // ( the area in a quadrant, `ZoneCertificate.h`: centred on its corner, the corner at 0 along an axis that does not cut )
            auto vert = [&]( int e, double &x, double &y ) { x = px[ e ]; y = py[ e ]; };
            const double r = cx && cy ? quad_area<true,true>( vert, nv, u, v ) : cx ? quad_area<true,false>( vert, nv, u, 0.0 ) : quad_area<false,true>( vert, nv, 0.0, v );
            if ( nk < 16 ) { kx[ nk ] = u; ky[ nk ] = v; kv[ nk++ ] = r; }
            return r;
        };
        if ( tree.tree ) {                               // ( the same sums, on the boxes of the tree )
            {                                            // ( most cells are in one box: the sums would give it all )
                const double c[ 2 ] = { xa + X0, ya + Y0 };
                const int z = tree.locate( c );
                const double *r = &tree.zr[ 4 * size_t( z ) ];
                if ( r[ 0 ] - X0 <= xa && r[ 2 ] - X0 >= xb && r[ 1 ] - Y0 <= ya && r[ 3 ] - Y0 >= yb ) { add( z, ar ); return; }
            }
            const int ca[ 2 ] = { ia, ja }, cb[ 2 ] = { ib, jb };
            const double o[ 2 ] = { X0, Y0 }, bl[ 2 ] = { xa, ya }, bh[ 2 ] = { xb, yb };
            tree.leaves( ca, cb, o, bl, bh, [&]( int z, const double *l, const double *h, int fm, int lm ) {
                const bool ex = lm & 1, ey = lm & 2, fx = fm & 1, fy = fm & 2;
                double a = F( h[ 0 ], h[ 1 ], ex, ey );
                if ( ! fx ) a -= F( l[ 0 ], h[ 1 ], false, ey );
                if ( ! fy ) a -= F( h[ 0 ], l[ 1 ], ex, false );
                if ( ! fx && ! fy ) a += F( l[ 0 ], l[ 1 ], false, false );
                add( z, a );
            } );
            return;
        }
        for ( int j = ja; j <= jb; ++j )
            for ( int k = ia; k <= ib; ++k ) {
                const double xl = gridx( k ), xr = gridx( k + 1 ), yl = gridy( j ), yr = gridy( j + 1 );
                // ( the first and last zones of the cell take what rounding would leave outside )
                const bool ex = k == ib, ey = j == jb;
                double a = F( xr, yr, ex, ey );
                if ( k > ia ) a -= F( xl, yr, false, ey );
                if ( j > ja ) a -= F( xr, yl, ex, false );
                if ( k > ia && j > ja ) a += F( xl, yl, false, false );
                add( j * GX + k, a );
            }
    }

    /// the cell `i`, its polygon relative to its seed. `extra`: an error on its vertices
    void put( Th &t, long long i, const double *px, const double *py, int nv, double ar, double extra ) const {
        double xa = 1e300, xb = -1e300, ya = 1e300, yb = -1e300, r = 0;
        for ( int e = 0; e < nv; ++e ) {
            xa = std::min( xa, px[ e ] ); xb = std::max( xb, px[ e ] ); ya = std::min( ya, py[ e ] ); yb = std::max( yb, py[ e ] );
            r = std::max( r, px[ e ] * px[ e ] + py[ e ] * py[ e ] );
        }
        r = std::sqrt( r );
        const double per = xb - xa + yb - ya;
        double tol = zone_piece_tol( r, per, hs ) + extra * per;
        if ( MX ) { MX[ i ] = float( X[ i ] + ( xa + xb ) / 2 ); MY[ i ] = float( Y[ i ] + ( ya + yb ) / 2 ); }
        if constexpr ( ! PER ) {
            if ( t.enrol ) enrol( t, i, 0, X[ i ] + ( xa + xb ) / 2, Y[ i ] + ( ya + yb ) / 2, X[ i ] + xa, X[ i ] + xb, Y[ i ] + ya, Y[ i ] + yb );
            split( t, i, X[ i ], Y[ i ], px, py, nv, ar, xa, xb, ya, yb, tol );
        } else {
            if ( int( t.rx.size() ) < nv + FM + 8 ) for ( auto *v : { &t.rx, &t.ry, &t.ox, &t.oy } ) v->resize( nv + FM + 64 );
            const double cx = ( xa + xb ) / 2, cy = ( ya + yb ) / 2, m0[ 2 ] = { X[ i ] + cx, Y[ i ] + cy };   // ( the middle of the cell, how far it goes from there )
            double rho = 0;
            for ( int e = 0; e < nv; ++e ) rho = std::max( rho, ( px[ e ] - cx ) * ( px[ e ] - cx ) + ( py[ e ] - cy ) * ( py[ e ] - cy ) );
            rho = std::sqrt( rho ) * ( 1 + 1e-9 ) + 1e-9 * size;
            auto room = [&]( const double *u, int e ) { return fb[ e ] - fnx[ e ] * u[ 0 ] - fny[ e ] * u[ 1 ]; };
            const double a[ 2 ] = { X[ i ], Y[ i ] };
            double landed = 0, q[ 2 ];
            bool any = false;
            auto moved = [&]( int g ) {                  // the polygon through `g`, in direct order
                xa = ya = 1e300; xb = yb = -1e300;
                const bool fl = img->flips( g );
                for ( int e = 0; e < nv; ++e ) {
                    const double v[ 2 ] = { px[ e ], py[ e ] }; double w[ 2 ]; img->vec( g, v, w );
                    const int o = fl ? nv - 1 - e : e;
                    t.rx[ o ] = w[ 0 ]; t.ry[ o ] = w[ 1 ];
                }
            };
            auto box = [&]( const double *x, const double *y, int m ) {
                xa = ya = 1e300; xb = yb = -1e300;
                for ( int e = 0; e < m; ++e ) { xa = std::min( xa, x[ e ] ); xb = std::max( xb, x[ e ] ); ya = std::min( ya, y[ e ] ); yb = std::max( yb, y[ e ] ); }
            };
            bool inside = true;
            for ( int e = 0; e < nf && inside; ++e ) inside = room( m0, e ) > rho;
            if ( inside ) {
                if ( t.enrol ) enrol( t, i, 0, m0[ 0 ], m0[ 1 ], a[ 0 ] + xa, a[ 0 ] + xb, a[ 1 ] + ya, a[ 1 ] + yb );
                split( t, i, a[ 0 ], a[ 1 ], px, py, nv, ar, xa, xb, ya, yb, tol );
                return;
            }
            for ( int w = 0; w < nd; ++w ) if ( room( m0, w ) <= rho )
                for ( int e = 0; e < nv; ++e ) if ( fnx[ w ] * ( a[ 0 ] + px[ e ] ) + fny[ w ] * ( a[ 1 ] + py[ e ] ) >= fb[ w ] - 1e-10 * size ) t.hit |= std::uint64_t( 1 ) << w;
            const double bx[ 4 ] = { a[ 0 ] + xa, a[ 0 ] + xb, a[ 1 ] + ya, a[ 1 ] + yb };
            tol += 2e-15 * size * per;                   // ( the walls of `F`: to the rounding of the domain )
            for ( int g = 0; g < img->nI; ++g ) {
                double u0[ 2 ];
                img->point( g, m0, u0 );
                bool out = false, in = true;
                for ( int e = 0; e < nf && ! out; ++e ) { const double s = room( u0, e ); out = s <= - rho; in &= s >= rho; }
                if ( out ) continue;
                if ( MX ) { MX[ i ] = float( u0[ 0 ] ); MY[ i ] = float( u0[ 1 ] ); }
                img->point( g, a, q );
                moved( g );
                double gb[ 4 ];
                box( t.rx.data(), t.ry.data(), nv );
                gb[ 0 ] = q[ 0 ] + xa; gb[ 1 ] = q[ 0 ] + xb; gb[ 2 ] = q[ 1 ] + ya; gb[ 3 ] = q[ 1 ] + yb;
                int m = nv;
                double *ux = t.rx.data(), *uy = t.ry.data(), *vx = t.ox.data(), *vy = t.oy.data();
                for ( int e = 0; e < nf && m >= 3 && ! in; ++e ) {
                    if ( room( u0, e ) >= rho ) continue;
                    const double b = fb[ e ] - fnx[ e ] * q[ 0 ] - fny[ e ] * q[ 1 ];
                    int k = 0;
                    for ( int s = 0; s < m; ++s ) {
                        const int f = s + 1 == m ? 0 : s + 1;
                        const double u = fnx[ e ] * ux[ s ] + fny[ e ] * uy[ s ] - b, v = fnx[ e ] * ux[ f ] + fny[ e ] * uy[ f ] - b;
                        if ( u <= 0 ) { vx[ k ] = ux[ s ]; vy[ k++ ] = uy[ s ]; }
                        if ( ( u < 0 && v > 0 ) || ( u > 0 && v < 0 ) ) { const double c = u / ( u - v ); vx[ k ] = ux[ s ] + c * ( ux[ f ] - ux[ s ] ); vy[ k++ ] = uy[ s ] + c * ( uy[ f ] - uy[ s ] ); }
                    }
                    m = k; std::swap( ux, vx ); std::swap( uy, vy );
                }
                if ( m < 3 ) continue;
                const double ap = in ? ar : area( ux, uy, m );
                if ( ! ( ap > 0 ) ) continue;
                if ( ! in ) box( ux, uy, m );
                if ( t.enrol ) { any = true; enrol( t, i, g, ( gb[ 0 ] + gb[ 1 ] ) / 2, ( gb[ 2 ] + gb[ 3 ] ) / 2, gb[ 0 ], gb[ 1 ], gb[ 2 ], gb[ 3 ] ); }
                split( t, i, q[ 0 ], q[ 1 ], ux, uy, m, ap, xa, xb, ya, yb, tol );
                landed += ap;
            }
            if ( t.enrol && ! any ) enrol( t, i, 0, m0[ 0 ], m0[ 1 ], bx[ 0 ], bx[ 1 ], bx[ 2 ], bx[ 3 ] );
            if ( ! ( std::fabs( landed - ar ) <= 64 * tol ) ) t.loose.push_back( i );
        }
    }
};

} // namespace sdotplan
} // namespace sdot
