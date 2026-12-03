#pragma once

// =====================================================================================
// THE PROOF of a 3D diagram made from a guess ( `Rings3D.h` ), as `Zones2D.h`: the volumes of the pieces of the cells ( each contains the true one )
// sum to the volume of a zone if and only if these pieces are the true ones. The same zones: boxes on the points closer to a fixed point
// than to its images, whatever the group ( a regular grid, or a tree under it, `ZoneTree.h` ). A wall of the start cell that a
// cell touches may hide something of it: the zones an image of which is beyond this wall are `open`, and prove nothing in this sweep.
// =====================================================================================

#include "Cell3.h"
#include "Images.h"
#include "ZoneTree.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <vector>

namespace sdot {
namespace sdotplan {

template<bool PER>
struct Zones3D {
    struct Th {
        std::vector<double> E, T;
        std::vector<int> pc, pz;                         ///< which cell in which zone ( the zones of a cell follow each other )
        std::vector<long long> loose;                    ///< the cells that the zones cannot prove
        Cell3 pool[ 3 ][ 2 ], mv, work;
        std::deque<Cell3> oct;                           ///< the pieces under the squares, by depth and axis ( tree )
        std::uint64_t hit = 0;
        bool list = true, bad = false, enrol = false;
        std::vector<double> box;                         ///< the box of the cells of each zone, `lo... hi...`
        std::vector<std::pair<int,int>> en;              ///< `( zone, cell and image )`
        void reset( int nz ) { E.assign( nz, 0 ); T.assign( nz, 0 ); pc.clear(); pz.clear(); loose.clear(); en.clear(); if ( enrol ) { box.resize( size_t( nz ) * 6 ); for ( int k = 0; k < nz * 6; ++k ) box[ k ] = k % 6 < 3 ? 1e300 : -1e300; } }
    };
    const Images<3,PER> *img = nullptr;
    ZoneTree<3> tree;                                    ///< the boxes
    int mode = 0;                                        ///< `SDOT_RINGS_ZONES`, see `ZoneTree.h`
    long long n = 0;
    double per_zone = 512, vf = 0;
    Cell3 F;                                             ///< `F`, absolute
    float *MX = nullptr, *MY = nullptr, *MZ = nullptr;   ///< where the middles of the cells go ( `mode` 3 ), or nothing
    int G[ 3 ] = { 1, 1, 1 }, NG = 1, NZ = 1;
    double lo[ 3 ], hi[ 3 ], size = 1, hs = 1;
    std::vector<double> fp;                              ///< the walls of `F`: unit normal, offset
    std::vector<double> za;
    std::vector<unsigned char> open;
    std::vector<std::uint64_t> beyond;                   ///< the walls of the start cell beyond which the zone has an image
    std::vector<int> wof;                                ///< the wall `-1 - w` of the start cell: where in `fp`
    std::uint64_t hit = 0;                               ///< those that a cell touches
    int in_a_row = 0;                                    ///< sweeps with most of the zones open
    bool ok = false;

    double grid( int a, int i ) const { return tree.edge( a, i ); }

    /// `base`: the start cell, absolute; `pos( i, p )`: seed `i`; `mass( tid, c )`: of the density in the cell `c` ( absolute, `mode` 1 ); `par( f )`: `f( tid )` on `nt` threads
    template<class Par,class Mass,class Pos>
    void setup( long long n_, const Images<3,PER> &img_, const Cell3 &base, double per_zone_, int mode_, int nt, Par &&par, Mass &&mass, Pos &&pos ) {
        img = &img_; ok = false; in_a_row = 0; n = n_; per_zone = per_zone_; mode = mode_;
        Cell3 &f = F;
        f.copy( base );
        double bl[ 3 ], bh[ 3 ];
        bounds( f, bl, bh );
        size = bh[ 0 ] - bl[ 0 ] + bh[ 1 ] - bl[ 1 ] + bh[ 2 ] - bl[ 2 ];
        fp.clear();
        auto wall = [&]( const Cell3 &q, int k ) { const double l = 1 / std::sqrt( q.pa[ k ] * q.pa[ k ] + q.pb[ k ] * q.pb[ k ] + q.pc[ k ] * q.pc[ k ] ); for ( double v : { q.pa[ k ] * l, q.pb[ k ] * l, q.pc[ k ] * l, q.po[ k ] * l } ) fp.push_back( v ); };
        for ( int k = 0; k < base.np; ++k ) wall( base, k );
        const int nd = base.np;
        wof.clear();
        for ( int k = 0; k < nd; ++k ) { const size_t w = size_t( -1 - base.id[ k ] ); if ( wof.size() <= w ) wof.resize( w + 1, 0 ); wof[ w ] = k; }
        if constexpr ( PER ) {
            const double p[ 3 ] = { ( bl[ 0 ] + bh[ 0 ] ) / 2 + 0.01319 * ( bh[ 0 ] - bl[ 0 ] ), ( bl[ 1 ] + bh[ 1 ] ) / 2 + 0.00737 * ( bh[ 1 ] - bl[ 1 ] ), ( bl[ 2 ] + bh[ 2 ] ) / 2 + 0.01071 * ( bh[ 2 ] - bl[ 2 ] ) };
            for ( int t = 1; t < img->nI; ++t ) {
                double q[ 3 ]; img->point( t, p, q );
                double e[ 3 ], l = 0, b = 0;
                for ( int a = 0; a < 3; ++a ) { e[ a ] = q[ a ] - p[ a ]; l += e[ a ] * e[ a ]; }
                l = std::sqrt( l );
                if ( ! ( l > 1e-6 * size ) ) return;
                for ( int a = 0; a < 3; ++a ) { e[ a ] /= l; b += e[ a ] * ( p[ a ] + q[ a ] ) / 2; }
                f.cut( e[ 0 ], e[ 1 ], e[ 2 ], b, t );
                if ( f.np > Cell3::PM - 8 ) f.compact();
                if ( f.fail || f.nv == 0 ) return;
            }
            f.compact();
            for ( int k = 0; k < f.np; ++k ) if ( f.id[ k ] >= 0 ) wall( f, k );
        }
        bounds( f, lo, hi );
        vf = f.measure();
        hs = std::cbrt( vf / double( n ) );
        this->nd = nd;
        if ( nd > 64 ) return;
        if ( ! make( nt, par, mass, pos, nullptr ) ) return;
        ok = true;
    }
    int nd = 0;

    /// `c`: `F` cut by the box `l, h` ( its faces on the box of `F` left out )
    void in_F( Cell3 &c, const double *l, const double *h ) const {
        c.copy( F );
        for ( int a = 0; a < 3; ++a ) {
            if ( l[ a ] > lo[ a ] ) c.cut( - ( a == 0 ), - ( a == 1 ), - ( a == 2 ), - l[ a ], -1 );
            if ( h[ a ] < hi[ a ] ) c.cut( a == 0, a == 1, a == 2, h[ a ], -1 );
        }
    }
    /// the boxes, their volumes, where their images go. `mid`: the middles of the cells ( `mode` 3; nothing: the seeds ). `false`: a cut failed
    template<class Par,class Mass,class Pos>
    bool make( int nt, Par &&par, Mass &&mass, Pos &&pos, const float *const *mid ) {
        const double top = mode ? std::max( 1, ZoneTree<3>::env( "SDOT_RINGS_ZTOP", 8 ) ) : 1;
        tree.grid( lo, hi, double( n ), per_zone, top, vf );
        if ( mode == 1 ) {                               // the mass of the density over each box, in cells
            const double fm = mass( 0, F );
            if ( fm > 0 ) {
                const double sc = double( n ) / fm;
                tree.build_weights( nt, par, [&]( int tid, const double *l, const double *h ) {
                    thread_local Cell3 c;
                    in_F( c, l, h );
                    if ( c.fail || c.nv == 0 ) return 0.0;
                    return mass( tid, c ) * sc;
                }, per_zone, ZoneTree<3>::env( "SDOT_RINGS_ZDEPTH", 12 ) );
            }
        } else if ( mode >= 2 ) {
            std::vector<std::uint32_t> idx;
            if ( mid ) tree.build_points( nt, par, n, [&]( long long i, int a ) { return double( mid[ a ][ i ] ); }, per_zone, idx );
            else {
                std::vector<double> ps( 3 * size_t( n ) );
                par( [&]( int tid ) { const long long b = n * tid / nt, e = n * ( tid + 1 ) / nt; for ( long long i = b; i < e; ++i ) pos( i, &ps[ 3 * i ] ); } );
                tree.build_points( nt, par, n, [&]( long long i, int a ) { return ps[ 3 * i + a ]; }, per_zone, idx );
            }
        }
        const double t_tree = ZoneTree<3>::clk();
        for ( int a = 0; a < 3; ++a ) G[ a ] = tree.G[ a ];
        NG = tree.NG; NZ = tree.NZ;
        za.assign( NZ, 0 ); open.assign( NZ, 0 ); beyond.assign( NZ, 0 ); hit = 0;
        std::atomic<bool> failed{ false };
        par( [&]( int tid ) {
            thread_local Cell3 c, d;
            const int b = int( ( long long )( tid ) * NZ / nt ), e = int( ( long long )( tid + 1 ) * NZ / nt );
            for ( int z = b; z < e; ++z ) {
                in_F( c, &tree.zr[ 6 * size_t( z ) ], &tree.zr[ 6 * size_t( z ) + 3 ] );
                if ( c.fail ) { failed = true; return; }
                if ( c.nv == 0 ) continue;
                double p[ 3 ] = { c.x[ 0 ], c.y[ 0 ], c.z[ 0 ] };
                d.copy( c, p );                          // ( measured in its own frame )
                za[ z ] = d.measure();
                if constexpr ( PER ) for ( int t = 0; t < img->nI; ++t ) {
                    for ( int v = 0; v < c.nv; ++v ) {
                        const double a[ 3 ] = { c.x[ v ], c.y[ v ], c.z[ v ] }; double u[ 3 ];
                        img->point( t, a, u );
                        for ( int w = 0; w < nd; ++w ) if ( fp[ 4 * w ] * u[ 0 ] + fp[ 4 * w + 1 ] * u[ 1 ] + fp[ 4 * w + 2 ] * u[ 2 ] > fp[ 4 * w + 3 ] + 1e-9 * size ) beyond[ z ] |= std::uint64_t( 1 ) << w;
                    }
                }
            }
        } );
        if ( std::getenv( "SDOT_RINGS_ZPROF" ) ) std::fprintf( stderr, "ZPROF n %lld nz %d ns/cell squares %.1f counts %.1f scatter %.1f tree %.1f zones %.1f\n", n, NZ, tree.prof[ 0 ] * 1e9 / n, tree.prof[ 1 ] * 1e9 / n, tree.prof[ 2 ] * 1e9 / n, tree.prof[ 3 ] * 1e9 / n, ( ZoneTree<3>::clk() - t_tree ) * 1e9 / n );
        return ! failed;
    }
    int mark_open() {
        int nb = 0;
        if constexpr ( PER ) for ( int z = 0; z < NZ; ++z ) nb += open[ z ] = ( beyond[ z ] & hit ) != 0;
        in_a_row = 2 * nb > NZ ? in_a_row + 1 : 0;
        if ( in_a_row == 4 ) ok = false;                 // ( the walk from now on )
        return nb;
    }
    static void bounds( const Cell3 &c, double *l, double *h ) {
        for ( int a = 0; a < 3; ++a ) { l[ a ] = 1e300; h[ a ] = -1e300; }
        for ( int v = 0; v < c.nv; ++v ) {
            const double q[ 3 ] = { c.x[ v ], c.y[ v ], c.z[ v ] };
            for ( int a = 0; a < 3; ++a ) { l[ a ] = std::min( l[ a ], q[ a ] ); h[ a ] = std::max( h[ a ], q[ a ] ); }
        }
    }

    /// the cell goes to the zone of a point of it, whose box grows ( nothing of the seeds here ). `c` ( maybe cut by `F` ) around `q`, `l, h`: the bounds of all of it
    void enrol( Th &t, long long i, int g, const Cell3 &c, const double *q, const double *l, const double *h ) const {
        double m[ 3 ] = { 0, 0, 0 };
        for ( int v = 0; v < c.nv; ++v ) { m[ 0 ] += c.x[ v ]; m[ 1 ] += c.y[ v ]; m[ 2 ] += c.z[ v ]; }
        for ( int a = 0; a < 3; ++a ) m[ a ] = m[ a ] / std::max( c.nv, 1 ) + q[ a ];
        grow( t, i, g, tree.locate( m ), q, l, h );
    }
    void grow( Th &t, long long i, int g, int z, const double *q, const double *l, const double *h ) const {
        for ( int a = 0; a < 3; ++a ) {
            const double e = 1e-13 * ( std::fabs( q[ a ] ) + h[ a ] - l[ a ] + size );
            t.box[ 6 * z + a ] = std::min( t.box[ 6 * z + a ], q[ a ] + l[ a ] - e ); t.box[ 6 * z + 3 + a ] = std::max( t.box[ 6 * z + 3 + a ], q[ a ] + h[ a ] + e );
        }
        t.en.push_back( { z, int( i + ( long long )( g ) * img->n ) } );
    }

    template<class Add> void pieces( Th &t, const Cell3 &src, double vol, const double *p, int ax, const int *l, const int *h, int *at, Add &add ) const {
        while ( ax < 3 && l[ ax ] == h[ ax ] ) { at[ ax ] = l[ ax ]; ++ax; }
        if ( ax == 3 ) { add( at, vol, src ); return; }
        Cell3 &piece = t.pool[ ax ][ 0 ], &rest = t.pool[ ax ][ 1 ];
        bool last = true;
        for ( int q = ax + 1; q < 3; ++q ) { last &= l[ q ] == h[ q ]; at[ q ] = l[ q ]; }
        double vr = vol;
        const Cell3 *cur = &src;
        for ( int k = l[ ax ]; k < h[ ax ]; ++k ) {
            const double g = grid( ax, k + 1 ) - p[ ax ];
            piece.copy( *cur );
            piece.cut( ax == 0, ax == 1, ax == 2, g, -100 );
            t.bad |= piece.fail;
            const double v = piece.nv ? piece.measure() : 0;
            at[ ax ] = k;
            if ( v > 0 ) { if ( last ) add( at, v, piece ); else pieces( t, piece, v, p, ax + 1, l, h, at, add ); }
            vr -= v;
            if ( ! last || k + 1 < h[ ax ] || tree.tree ) {   // ( the tree needs the rest itself, not only its volume )
                if ( cur != &rest ) { rest.copy( *cur ); cur = &rest; }
                rest.cut( - ( ax == 0 ), - ( ax == 1 ), - ( ax == 2 ), - g, -101 );
                t.bad |= rest.fail;
            }
        }
        at[ ax ] = h[ ax ];
        for ( int q = ax + 1; q < 3; ++q ) at[ q ] = l[ q ];
        if ( vr > 0 ) { if ( last ) add( at, vr, rest ); else if ( rest.nv ) pieces( t, rest, vr, p, ax + 1, l, h, at, add ); }
    }
    /// the piece `c` ( around `p`, volume `vol` ) in the node `v` of box `l, h`, halved along the axes `ax` and after ( `q`: the sides taken so far )
    template<class Leaf> void octree( Th &t, int v, const double *l, const double *h, const Cell3 &c, double vol, const double *p, int ax, int q, int depth, Leaf &&leaf ) const {
        if ( ax == 3 ) {
            const int k = tree.kid[ 8 * size_t( v ) + q ];
            if ( k < 0 ) { leaf( -1 - k, vol ); return; }
            double cl[ 3 ] = { l[ 0 ], l[ 1 ], l[ 2 ] }, ch[ 3 ] = { h[ 0 ], h[ 1 ], h[ 2 ] };
            ZoneTree<3>::half( q, cl, ch );
            octree( t, k, cl, ch, c, vol, p, 0, 0, depth + 1, leaf );
            return;
        }
        const double m = ( l[ ax ] + h[ ax ] ) / 2 - p[ ax ];
        double lo_ = 1e300, hi_ = -1e300;
        const double *cc = ax == 0 ? c.x : ax == 1 ? c.y : c.z;
        for ( int u = 0; u < c.nv; ++u ) { lo_ = std::min( lo_, cc[ u ] ); hi_ = std::max( hi_, cc[ u ] ); }
        if ( hi_ <= m ) { octree( t, v, l, h, c, vol, p, ax + 1, q, depth, leaf ); return; }
        if ( lo_ >= m ) { octree( t, v, l, h, c, vol, p, ax + 1, q | 1 << ax, depth, leaf ); return; }
        const size_t s = 2 * ( 3 * size_t( depth ) + ax );
        while ( t.oct.size() < s + 2 ) t.oct.emplace_back();   // ( a deque: the pieces above stay where they are )
        Cell3 &a = t.oct[ s ], &b = t.oct[ s + 1 ];
        a.copy( c ); a.cut( ax == 0, ax == 1, ax == 2, m, -100 );
        t.bad |= a.fail;
        const double va = a.nv ? a.measure() : 0, vb = vol - va;
        if ( va > 0 ) octree( t, v, l, h, a, va, p, ax + 1, q, depth, leaf );
        if ( vb > 0 ) {
            b.copy( c ); b.cut( - ( ax == 0 ), - ( ax == 1 ), - ( ax == 2 ), - m, -101 );
            t.bad |= b.fail;
            if ( b.nv ) octree( t, v, l, h, b, vb, p, ax + 1, q | 1 << ax, depth, leaf );
            else t.bad = true;                           // ( a volume and no piece: the walk decides )
        }
    }
    /// `c` around `p`, inside `F`. `false`: an open zone, or a cut that failed
    bool split( Th &t, long long i, const Cell3 &c, double vol, const double *p, double tol, double line, double sign ) const {
        double l[ 3 ], h[ 3 ];
        int a[ 3 ], b[ 3 ], at[ 3 ];
        bounds( c, l, h );
        for ( int k = 0; k < 3; ++k ) {
            const double s = G[ k ] / ( hi[ k ] - lo[ k ] );
            auto cl = [&]( double v ) { return std::min( std::max( int( v ), 0 ), G[ k ] - 1 ); };
            a[ k ] = cl( ( l[ k ] + p[ k ] - lo[ k ] ) * s ); b[ k ] = cl( ( h[ k ] + p[ k ] - lo[ k ] ) * s );
        }
        if ( a[ 0 ] != b[ 0 ] || a[ 1 ] != b[ 1 ] || a[ 2 ] != b[ 2 ] ) tol += line;
        bool good = true;
        t.bad = false;
        auto put_in = [&]( int z, double v, double tl ) {
            t.E[ z ] += sign * v; t.T[ z ] += tl * tl;
            if ( t.list ) { t.pc.push_back( int( i ) ); t.pz.push_back( z ); }
        };
        auto add = [&]( const int *q, double v, const Cell3 &pc ) {
            const int g = ( q[ 2 ] * G[ 1 ] + q[ 1 ] ) * G[ 0 ] + q[ 0 ];
            if ( ! tree.tree ) { put_in( g, v, tol ); return; }
            const int s = tree.sq[ g ];
            if ( s < 0 ) { put_in( -1 - s, v, tol ); return; }
            double cl[ 3 ], ch[ 3 ];                     // ( a piece in one box: no cut )
            bounds( pc, cl, ch );
            for ( int k = 0; k < 3; ++k ) cl[ k ] += p[ k ];
            const int z = tree.locate( cl );
            const double *r = &tree.zr[ 6 * size_t( z ) ];
            bool in = true;
            for ( int k = 0; k < 3; ++k ) in &= r[ k ] - p[ k ] <= cl[ k ] - p[ k ] && r[ 3 + k ] - p[ k ] >= ch[ k ];
            if ( in ) { put_in( z, v, tol ); return; }
            double bl[ 3 ], bh[ 3 ];
            tree.square_box( g, bl, bh );
            octree( t, s, bl, bh, pc, v, p, 0, 0, 0, [&]( int z, double w ) { put_in( z, w, tol + line ); } );
        };
        pieces( t, c, vol, p, 0, a, b, at, add );
        return good && ! t.bad;
    }
    /// the cell `i` of seed `p`, its volume. `sign`: -1 takes it back
    void put( Th &t, long long i, const Cell3 &c, double vol, const double *p, double sign = 1 ) const {
        const double r2 = c.reach2(), r = std::sqrt( r2 ) + hs;
        // ( the rounding errors of the cells are independent: their squares add up. A tolerance too small only costs walks. `line`: the grid lines, to the rounding of the domain )
        double tol = 6e-16 * r * r * r, line = 2e-16 * size * r * r;
        bool good = true;
        if ( MX ) {
            double m[ 3 ] = { 0, 0, 0 };
            for ( int v = 0; v < c.nv; ++v ) { m[ 0 ] += c.x[ v ]; m[ 1 ] += c.y[ v ]; m[ 2 ] += c.z[ v ]; }
            const double k = 1.0 / std::max( c.nv, 1 );
            MX[ i ] = float( p[ 0 ] + m[ 0 ] * k ); MY[ i ] = float( p[ 1 ] + m[ 1 ] * k ); MZ[ i ] = float( p[ 2 ] + m[ 2 ] * k );
        }
        double bl[ 3 ], bh[ 3 ];
        if constexpr ( ! PER ) { if ( t.enrol ) { bounds( c, bl, bh ); enrol( t, i, 0, c, p, bl, bh ); } good = split( t, i, c, vol, p, tol, line, sign ); }
        else {
            double q[ 3 ];
            double m[ 3 ] = { 0, 0, 0 }, rho = 0;        // ( the cell: a point of it, and how far it goes from there )
            for ( int k = 0; k < c.np; ++k ) if ( c.id[ k ] < 0 && c.Sx[ k ] * c.Sx[ k ] + c.Sy[ k ] * c.Sy[ k ] + c.Sz[ k ] * c.Sz[ k ] > 0 ) t.hit |= std::uint64_t( 1 ) << wof[ -1 - c.id[ k ] ];
            for ( int v = 0; v < c.nv; ++v ) { m[ 0 ] += c.x[ v ] / c.nv; m[ 1 ] += c.y[ v ] / c.nv; m[ 2 ] += c.z[ v ] / c.nv; }
            for ( int v = 0; v < c.nv; ++v ) { const double a = c.x[ v ] - m[ 0 ], b = c.y[ v ] - m[ 1 ], e = c.z[ v ] - m[ 2 ]; rho = std::max( rho, a * a + b * b + e * e ); }
            rho = std::sqrt( rho ) * ( 1 + 1e-9 ) + 1e-9 * size;
            auto room = [&]( int g, size_t w ) {         // what is left to the wall `w` of `F`, from the point of the image `g`
                const double a[ 3 ] = { p[ 0 ] + m[ 0 ], p[ 1 ] + m[ 1 ], p[ 2 ] + m[ 2 ] }; double u[ 3 ];
                img->point( g, a, u );
                return fp[ w + 3 ] - fp[ w ] * u[ 0 ] - fp[ w + 1 ] * u[ 1 ] - fp[ w + 2 ] * u[ 2 ];
            };
            bool inside = true;
            for ( size_t w = 0; w < fp.size() && inside; w += 4 ) inside = room( 0, w ) > rho;
            if ( inside ) {
                if ( t.enrol ) { bounds( c, bl, bh ); enrol( t, i, 0, c, p, bl, bh ); }
                good = split( t, i, c, vol, p, tol, line, sign );
            } else {
                double landed = 0;
                bool any = false;
                for ( int g = 0; g < img->nI; ++g ) {
                    bool out = false;
                    for ( size_t w = 0; w < fp.size() && ! out; w += 4 ) out = room( g, w ) <= - rho;
                    if ( out ) continue;
                    img->point( g, p, q );
                    t.mv.move( c, &img->L[ size_t( g ) * 9 ], img->flips( g ) );
                    if ( t.enrol ) bounds( t.mv, bl, bh );
                    for ( size_t w = 0; w < fp.size() && t.mv.nv; w += 4 ) {
                        const double b = fp[ w + 3 ] - fp[ w ] * q[ 0 ] - fp[ w + 1 ] * q[ 1 ] - fp[ w + 2 ] * q[ 2 ];
                        if ( room( g, w ) < rho ) t.mv.cut( fp[ w ], fp[ w + 1 ], fp[ w + 2 ], b, -102 );
                    }
                    good &= ! t.mv.fail;
                    if ( t.mv.nv == 0 && ! t.mv.fail ) continue;
                    const double v = t.mv.measure();
                    if ( t.enrol && ( v > 0 || t.mv.fail ) ) { any = true; enrol( t, i, g, t.mv, q, bl, bh ); }
                    if ( ! ( v > 0 ) ) continue;
                    good &= split( t, i, t.mv, v, q, tol + line, line, sign );
                    landed += v;
                }
                if ( t.enrol && ! any ) { bounds( c, bl, bh ); enrol( t, i, 0, c, p, bl, bh ); }
                good &= std::fabs( landed - vol ) <= 64 * ( tol + line );
            }
        }
        if ( ! good ) t.loose.push_back( i );
    }
};

} // namespace sdotplan
} // namespace sdot
