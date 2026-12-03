// THE RING-1 CELLS OF A 3D GRID: what they cost and what shapes they take, for the design of a dedicated 3D grid solver.
//
// Seeds at the integer points of an N^3 grid ( index units ), the domain its box [ -1/2, N - 1/2 ]^3, the plane toward the neighbour
// e in { -1, 0, 1 }^3: e . u <= ( |e|^2 + psi_0 - psi_e ) / 2, u relative to the seed.
//
//   exact   `sdotplan::Cell3`: the box cut by the 26 planes ( faces, edges, corners ), volume and face areas
//   octant  when no plane of mixed signs ( like ( 1, -1, 0 ) ) can cut, the cell is the union of its 8 octant pieces, each
//           { u >= 0, u( S ) <= h( S ) } over the 7 subsets S of the 3 axes. When the tightened h is SUBMODULAR the piece is a
//           polymatroid: closed forms for its volume and its face areas, no branch. Otherwise ( or a mixed plane cuts ): fallback
//
//   ./geom N field [ amp ] [ noise ] [ reps ]        field: a psi file ( N^3 float64, C order ), or "smooth" / "noise"
// build ( from this folder ):
//   c++ -std=c++23 -O3 -march=native -I ../../src/sdot/include geom.cpp -o geom
#include <sdot/sdotplan/Cell3.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using sdot::sdotplan::Cell3;
using SI = long long;
static double now() { return std::chrono::duration<double>( std::chrono::steady_clock::now().time_since_epoch() ).count(); }

static constexpr double INF = 1e300;

struct Grid {
    int N;
    std::vector<double> psi;
    SI idx( int a, int b, int c ) const { return ( SI( a ) * N + b ) * N + c; }
    bool in( int a, int b, int c ) const { return a >= 0 && b >= 0 && c >= 0 && a < N && b < N && c < N; }
    /// the offset of the plane toward e ( INF: no seed there )
    double h( int a, int b, int c, int ea, int eb, int ec ) const {
        if ( ! in( a + ea, b + eb, c + ec ) ) return INF;
        return 0.5 * ( ea * ea + eb * eb + ec * ec + psi[ idx( a, b, c ) ] - psi[ idx( a + ea, b + eb, c + ec ) ] );
    }
};

static int dir_id( int ea, int eb, int ec ) { return ( ea + 1 ) * 9 + ( eb + 1 ) * 3 + ( ec + 1 ); }   // 0 .. 26, 13 the seed

struct Out { double vol; double area[ 27 ]; double wall; };

/// the ring-1 cell by clipping
static bool exact( const Grid &g, int a, int b, int c, Cell3 &cell, Out &o ) {
    const double lo[ 3 ] = { -0.5 - a, -0.5 - b, -0.5 - c }, hi[ 3 ] = { g.N - 0.5 - a, g.N - 0.5 - b, g.N - 0.5 - c };
    cell.box( lo, hi );
    // ( faces, then edges, then corners )
    for ( int k = 1; k <= 3; ++k )
        for ( int ea = -1; ea <= 1; ++ea ) for ( int eb = -1; eb <= 1; ++eb ) for ( int ec = -1; ec <= 1; ++ec ) {
            if ( std::abs( ea ) + std::abs( eb ) + std::abs( ec ) != k ) continue;
            const double hh = g.h( a, b, c, ea, eb, ec );
            if ( hh < INF ) cell.cut( ea, eb, ec, hh, dir_id( ea, eb, ec ) );
        }
    if ( cell.fail ) return false;
    o.vol = cell.measure();
    std::memset( o.area, 0, sizeof o.area );
    o.wall = 0;
    for ( int k = 0; k < cell.np; ++k ) {
        const double ar = 0.5 * std::sqrt( cell.Sx[ k ] * cell.Sx[ k ] + cell.Sy[ k ] * cell.Sy[ k ] + cell.Sz[ k ] * cell.Sz[ k ] );
        if ( cell.id[ k ] >= 0 ) o.area[ cell.id[ k ] ] += ar; else o.wall += ar;
    }
    return true;
}

struct Fast { SI cells = 0, ok = 0, mixed = 0, nonsub = 0, neg = 0; SI nonsub_oct = 0, oct = 0; SI viol[ 4 ] = {}; };

/// the octant pieces. `false`: fallback ( a mixed plane may cut, a piece is not a polymatroid, the seed is not in its cell )
static bool center = true, unified = false;
static inline bool octants( const Grid &g, int a, int b, int c, Out &o, Fast &st, Cell3 *fallback ) {
    // the 27 offsets, with the walls for the faces
    double H[ 27 ];
    for ( int ea = -1; ea <= 1; ++ea ) for ( int eb = -1; eb <= 1; ++eb ) for ( int ec = -1; ec <= 1; ++ec )
        H[ dir_id( ea, eb, ec ) ] = ( ea | eb | ec ) ? g.h( a, b, c, ea, eb, ec ) : 0;
    const int p[ 3 ] = { a, b, c };
    std::memset( o.area, 0, sizeof o.area );
    o.vol = 0; o.wall = 0;
    bool good = true;
    // the centre of the decomposition: between the two face planes of each axis ( a linear psi only translates the cell )
    double ctr[ 3 ];
    for ( int d = 0; d < 3; ++d ) {
        int ep[ 3 ] = { 0, 0, 0 }; ep[ d ] = 1;
        const double hp = std::min( H[ dir_id( ep[ 0 ], ep[ 1 ], ep[ 2 ] ) ], g.N - 0.5 - p[ d ] ), hm = std::min( H[ dir_id( -ep[ 0 ], -ep[ 1 ], -ep[ 2 ] ) ], p[ d ] + 0.5 );
        ctr[ d ] = center ? 0.5 * ( hp - hm ) : 0;
    }
    // ( the offsets seen from the centre )
    for ( int ea = -1; ea <= 1; ++ea ) for ( int eb = -1; eb <= 1; ++eb ) for ( int ec = -1; ec <= 1; ++ec )
        if ( H[ dir_id( ea, eb, ec ) ] < INF ) H[ dir_id( ea, eb, ec ) ] -= ea * ctr[ 0 ] + eb * ctr[ 1 ] + ec * ctr[ 2 ];
    for ( int oc = 0; oc < 8; ++oc ) {
        const int s[ 3 ] = { oc & 1 ? 1 : -1, oc & 2 ? 1 : -1, oc & 4 ? 1 : -1 };
        auto D = [&]( int m ) { return dir_id( m & 1 ? s[ 0 ] : 0, m & 2 ? s[ 1 ] : 0, m & 4 ? s[ 2 ] : 0 ); };   // ( m: the subset, bits )
        double wall[ 3 ];
        for ( int d = 0; d < 3; ++d ) wall[ d ] = ( s[ d ] > 0 ? g.N - 0.5 - p[ d ] : p[ d ] + 0.5 ) - s[ d ] * ctr[ d ];
        const double h1 = std::min( H[ D( 1 ) ], wall[ 0 ] ), h2 = std::min( H[ D( 2 ) ], wall[ 1 ] ), h3 = std::min( H[ D( 4 ) ], wall[ 2 ] );
        const double h12 = H[ D( 3 ) ], h13 = H[ D( 5 ) ], h23 = H[ D( 6 ) ], h123 = H[ D( 7 ) ];
        const double f1 = std::min( std::min( h1, h12 ), std::min( h13, h123 ) );
        const double f2 = std::min( std::min( h2, h12 ), std::min( h23, h123 ) );
        const double f3 = std::min( std::min( h3, h13 ), std::min( h23, h123 ) );
        const double f12 = std::min( std::min( h12, h123 ), f1 + f2 );
        const double f13 = std::min( std::min( h13, h123 ), f1 + f3 );
        const double f23 = std::min( std::min( h23, h123 ), f2 + f3 );
        const double f123 = std::min( std::min( std::min( h123, f12 + f3 ), std::min( f13 + f2, f23 + f1 ) ), 0.5 * ( f12 + f13 + f23 ) );
        ++st.oct;
        if ( f1 < 0 || f2 < 0 || f3 < 0 ) { ++st.neg; good = false; continue; }
        const double e = 1e-13;
        // the mixed planes: max of u( P ) - u( N ) on the piece is f( P ) ( the piece is down-closed, f the true maxima )
        const double F[ 8 ] = { 0, f1, f2, f12, f3, f13, f23, f123 };
        for ( int ea = -1; ea <= 1; ++ea ) for ( int eb = -1; eb <= 1; ++eb ) for ( int ec = -1; ec <= 1; ++ec ) {
            const int e3[ 3 ] = { ea, eb, ec };
            int P = 0, Nn = 0;
            for ( int d = 0; d < 3; ++d ) { P |= ( e3[ d ] == s[ d ] ) << d; Nn |= ( e3[ d ] == -s[ d ] ) << d; }
            if ( P && Nn && F[ P ] > H[ dir_id( ea, eb, ec ) ] + e ) { ++st.mixed; good = false; }
        }
        const int viol = ( f12 + f13 < f123 + f1 - e ) + ( f12 + f23 < f123 + f2 - e ) + ( f13 + f23 < f123 + f3 - e );
        if ( viol ) { ++st.nonsub_oct; st.viol[ viol ]++; }
        if ( viol && unified ) {
            // the same faces, with triangles cut off the edge faces where the submodularity fails ( v_i > 0 )
            auto pp = []( double x ) { return x > 0 ? x : 0.0; };
            const double v1 = f1 + f123 - f12 - f13, v2 = f2 + f123 - f12 - f23, v3 = f3 + f123 - f13 - f23;
            auto Ai = [&]( double fi, double fij, double fik, double vi ) { const double gj = fij - fi, gk = fik - fi; const double t = pp( -vi ); return gj * gk - 0.5 * t * t; };
            const double A1 = Ai( f1, f12, f13, v1 ), A2 = Ai( f2, f12, f23, v2 ), A3 = Ai( f3, f13, f23, v3 );
            const double r2 = std::sqrt( 2.0 ), r3 = std::sqrt( 3.0 );
            const double q1 = pp( v1 ), q2 = pp( v2 ), q3 = pp( v3 );
            const double A12 = r2 * ( ( f1 + f2 - f12 ) * ( f123 - f12 ) - 0.5 * ( q1 * q1 + q2 * q2 ) );
            const double A13 = r2 * ( ( f1 + f3 - f13 ) * ( f123 - f13 ) - 0.5 * ( q1 * q1 + q3 * q3 ) );
            const double A23 = r2 * ( ( f2 + f3 - f23 ) * ( f123 - f23 ) - 0.5 * ( q2 * q2 + q3 * q3 ) );
            const double T = f12 + f13 + f23 - 2 * f123, w1 = pp( -v1 ), w2 = pp( -v2 ), w3 = pp( -v3 );
            const double A123 = 0.5 * r3 * ( T * T - w1 * w1 - w2 * w2 - w3 * w3 );
            o.vol += ( f1 * A1 + f2 * A2 + f3 * A3 + ( f12 * A12 + f13 * A13 + f23 * A23 ) / r2 + f123 * A123 / r3 ) / 3;
            const double hf[ 3 ] = { H[ D( 1 ) ], H[ D( 2 ) ], H[ D( 4 ) ] }, Af[ 3 ] = { A1, A2, A3 };
            for ( int d = 0; d < 3; ++d ) { if ( wall[ d ] < hf[ d ] ) o.wall += Af[ d ]; else o.area[ D( 1 << d ) ] += Af[ d ]; }
            o.area[ D( 3 ) ] += A12; o.area[ D( 5 ) ] += A13; o.area[ D( 6 ) ] += A23; o.area[ D( 7 ) ] += A123;
            continue;
        }
        if ( viol ) {
            if ( ! fallback ) { good = false; continue; }
            // the piece by clipping, in octant coordinates: the box [ 0, f ], the edges, the corner
            Cell3 &q = *fallback;
            const double lo[ 3 ] = { 0, 0, 0 }, hi[ 3 ] = { f1, f2, f3 };
            q.box( lo, hi );
            q.cut( 1, 1, 0, f12, D( 3 ) ); q.cut( 1, 0, 1, f13, D( 5 ) ); q.cut( 0, 1, 1, f23, D( 6 ) ); q.cut( 1, 1, 1, f123, D( 7 ) );
            if ( q.fail ) { good = false; continue; }
            o.vol += q.measure();
            const double hf[ 3 ] = { H[ D( 1 ) ], H[ D( 2 ) ], H[ D( 4 ) ] };
            for ( int k = 0; k < q.np; ++k ) {
                const double ar = 0.5 * std::sqrt( q.Sx[ k ] * q.Sx[ k ] + q.Sy[ k ] * q.Sy[ k ] + q.Sz[ k ] * q.Sz[ k ] );
                if ( q.id[ k ] >= 0 ) { o.area[ q.id[ k ] ] += ar; continue; }
                const int w = -1 - q.id[ k ], d = w / 2;
                if ( ! ( w & 1 ) ) continue;                          // ( the walls of the octant, inside the cell )
                if ( wall[ d ] < hf[ d ] ) o.wall += ar; else o.area[ D( 1 << d ) ] += ar;
            }
            continue;
        }
        // areas: faces { i } ( a 2D polymatroid ), { i, j } ( a segment x a height ), { 1, 2, 3 } ( a hexagon )
        auto Ai = [&]( double fi, double fij, double fik ) { const double gj = fij - fi, gk = fik - fi, gjk = f123 - fi, t = gj + gk - gjk; return gj * gk - 0.5 * t * t; };
        const double A1 = Ai( f1, f12, f13 ), A2 = Ai( f2, f12, f23 ), A3 = Ai( f3, f13, f23 );
        const double r2 = std::sqrt( 2.0 ), r3 = std::sqrt( 3.0 );
        const double A12 = r2 * ( f1 + f2 - f12 ) * ( f123 - f12 ), A13 = r2 * ( f1 + f3 - f13 ) * ( f123 - f13 ), A23 = r2 * ( f2 + f3 - f23 ) * ( f123 - f23 );
        const double T = f12 + f13 + f23 - 2 * f123, c1 = f1 + f23 - f123, c2 = f2 + f13 - f123, c3 = f3 + f12 - f123;
        const double A123 = 0.5 * r3 * ( T * T - ( T - c1 ) * ( T - c1 ) - ( T - c2 ) * ( T - c2 ) - ( T - c3 ) * ( T - c3 ) );
        o.vol += ( f1 * A1 + f2 * A2 + f3 * A3 + ( f12 * A12 + f13 * A13 + f23 * A23 ) / r2 + f123 * A123 / r3 ) / 3;
        // ( a face's area goes to its neighbour, or to the wall when the wall is nearer )
        const double hf[ 3 ] = { H[ D( 1 ) ], H[ D( 2 ) ], H[ D( 4 ) ] }, Af[ 3 ] = { A1, A2, A3 };
        for ( int d = 0; d < 3; ++d ) { if ( wall[ d ] < hf[ d ] ) o.wall += Af[ d ]; else o.area[ D( 1 << d ) ] += Af[ d ]; }
        o.area[ D( 3 ) ] += A12; o.area[ D( 5 ) ] += A13; o.area[ D( 6 ) ] += A23; o.area[ D( 7 ) ] += A123;
    }
    return good;
}

int main( int argc, char **argv ) {
    Grid g;
    g.N = std::atoi( argv[ 1 ] );
    const SI n = SI( g.N ) * g.N * g.N;
    const std::string field = argv[ 2 ];
    const double amp = argc > 3 ? std::atof( argv[ 3 ] ) : 0.3, noise = argc > 4 ? std::atof( argv[ 4 ] ) : 0;
    const int reps = argc > 5 ? std::atoi( argv[ 5 ] ) : 1;
    center = ! std::getenv( "SEED_CENTRE" );
    g.psi.resize( n );
    if ( field == "smooth" || field == "noise" ) {
        std::mt19937_64 rng( 1 );
        std::uniform_real_distribution<double> U( -1, 1 );
        const double k = 2 * M_PI / g.N;
        for ( int a = 0; a < g.N; ++a ) for ( int b = 0; b < g.N; ++b ) for ( int c = 0; c < g.N; ++c )
            g.psi[ g.idx( a, b, c ) ] = amp * g.N * ( std::sin( 1.3 * k * a + 0.4 ) * std::cos( 0.9 * k * b ) + 0.7 * std::sin( k * ( b + c ) ) * std::cos( 1.1 * k * a ) ) / ( 2 * M_PI )
                                        + noise * U( rng );
    } else {
        FILE *f = std::fopen( field.c_str(), "rb" );
        if ( ! f || std::fread( g.psi.data(), 8, n, f ) != size_t( n ) ) { std::printf( "cannot read %s\n", field.c_str() ); return 1; }
        std::fclose( f );
    }
    // the differences of psi between neighbours, to say how far from the uniform grid
    double dmax = 0, dsum = 0;
    for ( int a = 0; a + 1 < g.N; ++a ) for ( int b = 0; b < g.N; ++b ) for ( int c = 0; c < g.N; ++c ) { const double d = std::abs( g.psi[ g.idx( a + 1, b, c ) ] - g.psi[ g.idx( a, b, c ) ] ); dmax = std::max( dmax, d ); dsum += d; }
    std::printf( "%s N %d: |dpsi| along a: mean %.3g, max %.3g ( index units )\n", field.c_str(), g.N, dsum / ( SI( g.N - 1 ) * g.N * g.N ), dmax );

    // the exact cells: time, and the shapes ( how many faces, which planes have area )
    std::vector<Out> ex( n );
    Cell3 cell;
    SI fails = 0, mixed_area = 0, corner_area = 0, edge_area = 0;
    double t0 = now();
    for ( int r = 0; r < reps; ++r )
        for ( int a = 0; a < g.N; ++a ) for ( int b = 0; b < g.N; ++b ) for ( int c = 0; c < g.N; ++c )
            fails += ! exact( g, a, b, c, cell, ex[ g.idx( a, b, c ) ] );
    const double te = ( now() - t0 ) / reps;
    double np_sum = 0;
    for ( SI i = 0; i < n; ++i ) {
        bool m = false, co = false, ed = false;
        for ( int ea = -1; ea <= 1; ++ea ) for ( int eb = -1; eb <= 1; ++eb ) for ( int ec = -1; ec <= 1; ++ec ) {
            const double ar = ex[ i ].area[ dir_id( ea, eb, ec ) ];
            if ( ar < 1e-12 ) continue;
            const bool mix = ( ea * eb < 0 ) || ( ea * ec < 0 ) || ( eb * ec < 0 );
            m |= mix;
            const int k = std::abs( ea ) + std::abs( eb ) + std::abs( ec );
            co |= k == 3 && ! mix; ed |= k == 2 && ! mix;
            np_sum += 1;
        }
        mixed_area += m; corner_area += co; edge_area += ed;
    }
    { double sv = 0; for ( SI i = 0; i < n; ++i ) sv += ex[ i ].vol; std::printf( "ring 1: sum of the volumes - the box = %.3e ( > 0: some cells need more than ring 1 )\n", sv - double( n ) ); }
    std::printf( "exact ( Cell3, 26 cuts ): %.0f ns / cell ( 1 thread ), %lld fails; faces with area per cell %.2f; an edge face %.1f %%, a corner face %.1f %%\n",
                 1e9 * te / n, fails, np_sum / n, 100.0 * edge_area / n, 100.0 * corner_area / n );

    // the octant pieces ( `hy`: the octants that are not polymatroids clipped )
    for ( int hy = 0; hy < 3; ++hy ) {
    unified = hy == 2;
    std::vector<Out> fa( n );
    std::vector<char> good( n );
    Fast st;
    Cell3 q;
    t0 = now();
    for ( int r = 0; r < reps; ++r ) {
        st = Fast{};
        for ( int a = 0; a < g.N; ++a ) for ( int b = 0; b < g.N; ++b ) for ( int c = 0; c < g.N; ++c ) {
            const SI i = g.idx( a, b, c );
            good[ i ] = octants( g, a, b, c, fa[ i ], st, hy ? &q : nullptr );
        }
    }
    const double tf = ( now() - t0 ) / reps;
    SI ok = 0;
    double ev = 0, ea = 0;
    for ( SI i = 0; i < n; ++i ) {
        if ( ! good[ i ] ) continue;
        ++ok;
        ev = std::max( ev, std::abs( fa[ i ].vol - ex[ i ].vol ) );
        for ( int k = 0; k < 27; ++k ) ea = std::max( ea, std::abs( fa[ i ].area[ k ] - ex[ i ].area[ k ] ) );
        ea = std::max( ea, std::abs( fa[ i ].wall - ex[ i ].wall ) );
    }
    std::printf( "octant pieces ( scalar%s ): %.0f ns / cell; taken %.2f %% of the cells; octants not submodular %.2f %% ( 1, 2, 3 axes: %lld %lld %lld ), seed out %.2f %%, mixed plane cuts %lld; "
                 "max |dvol| %.1e, max |darea| %.1e\n", hy == 2 ? ", unified formula" : hy ? ", the others clipped" : "",
                 1e9 * tf / n, 100.0 * ok / n, 100.0 * st.nonsub_oct / st.oct, st.viol[ 1 ], st.viol[ 2 ], st.viol[ 3 ], 100.0 * st.neg / st.oct, st.mixed, ev, ea );
    }
    return 0;
}
