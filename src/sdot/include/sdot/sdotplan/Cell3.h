#pragma once

// =====================================================================================
// A 3D CELL BY ITS DUAL, for the sweeps from a guess ( `Rings3D.h` ): a vertex is an oriented triangle of planes, and `tab[ a ][ b ]` the triangle
// that holds the oriented edge ( a, b ). A cut reads the signs of the vertices, walks on the border of what it removes, and the area vectors come from the half edges:
// no adjacency is stored, nothing is kept from a cell to the next. Coordinates relative to the seed.
//
// The signs of a cut may be noise ( many planes through a point ): then the border is not one cycle, `fail`, and the cell goes to the walk.
// =====================================================================================

#include <cmath>
#include <cstdint>

namespace sdot {
namespace sdotplan {

struct alignas( 64 ) Cell3 {
    static constexpr int PM = 64, VM = 128;
    double x[ VM ], y[ VM ], z[ VM ], s[ VM ];
    std::uint8_t t[ VM ][ 3 ], tab[ PM ][ PM ];
    double pa[ PM ], pb[ PM ], pc[ PM ], po[ PM ], Sx[ PM ], Sy[ PM ], Sz[ PM ];
    int id[ PM ], np = 0, nv = 0;
    bool fail = false;

    void put( int v, int a, int b, int c ) {
        t[ v ][ 0 ] = std::uint8_t( a ); t[ v ][ 1 ] = std::uint8_t( b ); t[ v ][ 2 ] = std::uint8_t( c );
        tab[ a ][ b ] = tab[ b ][ c ] = tab[ c ][ a ] = std::uint8_t( v );
    }
    /// what is used of `o`, seen from `p`
    void copy( const Cell3 &o, const double *p = nullptr ) {
        np = o.np; nv = o.nv; fail = o.fail;
        const double X = p ? p[ 0 ] : 0, Y = p ? p[ 1 ] : 0, Z = p ? p[ 2 ] : 0;
        for ( int v = 0; v < nv; ++v ) { x[ v ] = o.x[ v ] - X; y[ v ] = o.y[ v ] - Y; z[ v ] = o.z[ v ] - Z; }
        for ( int k = 0; k < np; ++k ) { pa[ k ] = o.pa[ k ]; pb[ k ] = o.pb[ k ]; pc[ k ] = o.pc[ k ]; po[ k ] = o.po[ k ] - pa[ k ] * X - pb[ k ] * Y - pc[ k ] * Z; id[ k ] = o.id[ k ]; }
        for ( int v = 0; v < nv; ++v ) put( v, o.t[ v ][ 0 ], o.t[ v ][ 1 ], o.t[ v ][ 2 ] );
    }
    /// `o` through the isometry of linear part `L` ( `flip`: it reverses the orientation )
    void move( const Cell3 &o, const double *L, bool flip ) {
        np = o.np; nv = o.nv; fail = o.fail;
        auto ap = [&]( double a, double b, double c, double &u, double &v, double &w ) { u = L[ 0 ] * a + L[ 1 ] * b + L[ 2 ] * c; v = L[ 3 ] * a + L[ 4 ] * b + L[ 5 ] * c; w = L[ 6 ] * a + L[ 7 ] * b + L[ 8 ] * c; };
        for ( int v = 0; v < nv; ++v ) ap( o.x[ v ], o.y[ v ], o.z[ v ], x[ v ], y[ v ], z[ v ] );
        for ( int k = 0; k < np; ++k ) { ap( o.pa[ k ], o.pb[ k ], o.pc[ k ], pa[ k ], pb[ k ], pc[ k ] ); po[ k ] = o.po[ k ]; id[ k ] = o.id[ k ]; }
        for ( int v = 0; v < nv; ++v ) put( v, o.t[ v ][ 0 ], o.t[ v ][ flip ? 2 : 1 ], o.t[ v ][ flip ? 1 : 2 ] );
    }
    /// the box `[ lo, hi ]`, its walls named `-1 ... -6`
    void box( const double *lo, const double *hi ) {
        fail = false; np = 6; nv = 8;
        for ( int d = 0; d < 6; ++d ) { const int a = d / 2, up = d & 1; pa[ d ] = pb[ d ] = pc[ d ] = 0; ( a == 0 ? pa : a == 1 ? pb : pc )[ d ] = up ? 1 : -1; po[ d ] = up ? hi[ a ] : - lo[ a ]; id[ d ] = -1 - d; }
        for ( int v = 0; v < 8; ++v ) {
            const int i = v & 1, j = v >> 1 & 1, k = v >> 2;
            x[ v ] = i ? hi[ 0 ] : lo[ 0 ]; y[ v ] = j ? hi[ 1 ] : lo[ 1 ]; z[ v ] = k ? hi[ 2 ] : lo[ 2 ];
            if ( ( i + j + k ) & 1 ) put( v, i, 2 + j, 4 + k ); else put( v, 2 + j, i, 4 + k );
        }
    }
    /// the planes that carry a vertex, numbered again
    void compact() {
        int to[ PM ], m = 0;
        for ( int k = 0; k < np; ++k ) to[ k ] = -1;
        for ( int v = 0; v < nv; ++v ) for ( int r = 0; r < 3; ++r ) to[ t[ v ][ r ] ] = 0;
        for ( int k = 0; k < np; ++k ) if ( to[ k ] == 0 ) { to[ k ] = m; pa[ m ] = pa[ k ]; pb[ m ] = pb[ k ]; pc[ m ] = pc[ k ]; po[ m ] = po[ k ]; id[ m ] = id[ k ]; ++m; }
        np = m;
        for ( int v = 0; v < nv; ++v ) put( v, to[ t[ v ][ 0 ] ], to[ t[ v ][ 1 ] ], to[ t[ v ][ 2 ] ] );
    }
    /// keeps `a x + b y + c z <= o`. `true`: the cell has changed
    bool cut( double a, double b, double c, double o, int who ) {
        if ( nv == 0 || fail ) return false;
        int cf[ 2 * VM ], m = 0;
        for ( int v = 0; v < nv; ++v ) s[ v ] = a * x[ v ] + b * y[ v ] + c * z[ v ] - o;
        for ( int v = 0; v < nv; ++v ) { cf[ m ] = v; m += s[ v ] > 0; }
        if ( m == 0 ) return false;
        if ( m == nv ) { nv = 0; return true; }
        if ( np == PM ) { fail = true; return false; }
        const int k = np;
        std::uint8_t na[ VM ], nb[ VM ];
        int nn = 0;
        double nx[ VM ], ny[ VM ], nz[ VM ];
        for ( int q = 0; q < m; ++q ) {
            const int v = cf[ q ];
            for ( int r = 0; r < 3; ++r ) {
                const int e = t[ v ][ r ], f = t[ v ][ r == 2 ? 0 : r + 1 ], w = tab[ f ][ e ];
                if ( s[ w ] > 0 ) continue;
                if ( nn == VM ) { fail = true; return false; }
                const double l = s[ v ] / ( s[ v ] - s[ w ] );
                na[ nn ] = std::uint8_t( e ); nb[ nn ] = std::uint8_t( f );
                nx[ nn ] = x[ v ] + l * ( x[ w ] - x[ v ] ); ny[ nn ] = y[ v ] + l * ( y[ w ] - y[ v ] ); nz[ nn ] = z[ v ] + l * ( z[ w ] - z[ v ] ); ++nn;
            }
        }
        std::uint8_t nxt[ PM ];
        std::uint64_t from = 0;
        for ( int q = 0; q < nn; ++q ) { if ( from >> na[ q ] & 1 ) { fail = true; return false; } from |= std::uint64_t( 1 ) << na[ q ]; nxt[ na[ q ] ] = nb[ q ]; }
        int len = 0;
        if ( nn ) for ( int u = na[ 0 ]; ; ) { u = nxt[ u ]; ++len; if ( u == na[ 0 ] || len > nn || ! ( from >> u & 1 ) ) break; }
        if ( nn < 3 || len != nn || nv + nn - m > VM ) { fail = true; return false; }
        pa[ k ] = a; pb[ k ] = b; pc[ k ] = c; po[ k ] = o; id[ k ] = who; ++np;
        for ( int q = m; q < nn; ++q ) cf[ q ] = nv++;
        for ( int q = 0; q < nn; ++q ) { const int v = cf[ q ]; x[ v ] = nx[ q ]; y[ v ] = ny[ q ]; z[ v ] = nz[ q ]; put( v, na[ q ], nb[ q ], k ); }
        for ( int q = m - 1; q >= nn; --q ) {            // ( `cf` is increasing: the holes, from the last )
            const int v = cf[ q ], u = --nv;
            if ( v != u ) { x[ v ] = x[ u ]; y[ v ] = y[ u ]; z[ v ] = z[ u ]; put( v, t[ u ][ 0 ], t[ u ][ 1 ], t[ u ][ 2 ] ); }
        }
        return true;
    }
    /// the volume; `S`: twice the area vectors of the faces
    double measure() {
        for ( int k = 0; k < np; ++k ) Sx[ k ] = Sy[ k ] = Sz[ k ] = 0;
        for ( int v = 0; v < nv; ++v ) for ( int r = 0; r < 3; ++r ) {
            const int a = t[ v ][ r ], c = t[ v ][ r == 0 ? 2 : r - 1 ], w = tab[ a ][ c ];   // ( on the face `a`: the next vertex )
            Sx[ a ] += y[ v ] * z[ w ] - z[ v ] * y[ w ]; Sy[ a ] += z[ v ] * x[ w ] - x[ v ] * z[ w ]; Sz[ a ] += x[ v ] * y[ w ] - y[ v ] * x[ w ];
        }
        double vol = 0;
        for ( int k = 0; k < np; ++k ) vol += ( pa[ k ] * Sx[ k ] + pb[ k ] * Sy[ k ] + pc[ k ] * Sz[ k ] ) * po[ k ] / ( pa[ k ] * pa[ k ] + pb[ k ] * pb[ k ] + pc[ k ] * pc[ k ] );
        return vol / 6;
    }
    double reach2() const { double r = 0; for ( int v = 0; v < nv; ++v ) { const double q = x[ v ] * x[ v ] + y[ v ] * y[ v ] + z[ v ] * z[ v ]; r = q > r ? q : r; } return r; }
    /// across the edge that leaves the plane `t[ v ][ r ]`
    int across( int v, int r ) const { return tab[ t[ v ][ r == 0 ? 2 : r - 1 ] ][ t[ v ][ r == 2 ? 0 : r + 1 ] ]; }
};

} // namespace sdotplan
} // namespace sdot
