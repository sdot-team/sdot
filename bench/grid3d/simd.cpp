// THE OCTANT FORMULA ON B CELLS AT ONCE ( lanes along c, structure of arrays, loops the compiler vectorizes ) against the scalar one of
// `grid/Octant3.h`: the same values, and the time per cell. A first measure of what SIMD gives, before an asimd kernel.
//   ./simd N field [ reps ]          field: a psi file ( N^3 float64 ), or "smooth"
// build ( from this folder ):
//   c++ -std=c++23 -O3 -march=native -ffp-contract=off -I ../../src/sdot/include simd.cpp -o simd
#include <sdot/grid/Octant3.h>
#include <asimd/asimd.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace sdot::grid;
using SI = long long;
static double now() { return std::chrono::duration<double>( std::chrono::steady_clock::now().time_since_epoch() ).count(); }

template<int B>
struct Lanes {
    // inputs: the 27 offsets and the walls of B cells
    double H[ 27 ][ B ], wlo[ 3 ][ B ], whi[ 3 ][ B ];
    // outputs
    double vol[ B ], area[ 27 ][ B ], wall[ 6 ][ B ];
    bool ok[ B ];

    void run( double tol = 1e-12 ) {
        double c[ 3 ][ B ], G[ 27 ][ B ];
        for( int d = 0; d < 3; ++d ) {
            const int ep = dir3( d == 0, d == 1, d == 2 ), em = dir3( -( d == 0 ), -( d == 1 ), -( d == 2 ) );
            for( int l = 0; l < B; ++l ) c[ d ][ l ] = 0.5 * ( std::min( H[ ep ][ l ], whi[ d ][ l ] ) - std::min( H[ em ][ l ], wlo[ d ][ l ] ) );
        }
        for( int k = 0; k < 27; ++k ) {
            const int ea = k / 9 - 1, eb = k / 3 % 3 - 1, ec = k % 3 - 1;
            for( int l = 0; l < B; ++l ) G[ k ][ l ] = H[ k ][ l ] - ( ea * c[ 0 ][ l ] + eb * c[ 1 ][ l ] + ec * c[ 2 ][ l ] );   // ( inf stays inf )
        }
        for( int l = 0; l < B; ++l ) { vol[ l ] = 0; ok[ l ] = true; }
        for( int k = 0; k < 27; ++k ) for( int l = 0; l < B; ++l ) area[ k ][ l ] = 0;
        for( int q = 0; q < 6; ++q ) for( int l = 0; l < B; ++l ) wall[ q ][ l ] = 0;
        const double r2 = std::sqrt( 2.0 ), r3 = std::sqrt( 3.0 );
        for( int oc = 0; oc < 8; ++oc ) {
            const int s0 = oc & 1 ? 1 : -1, s1 = oc & 2 ? 1 : -1, s2 = oc & 4 ? 1 : -1;
            const int D1 = dir3( s0, 0, 0 ), D2 = dir3( 0, s1, 0 ), D3 = dir3( 0, 0, s2 ), D12 = dir3( s0, s1, 0 ), D13 = dir3( s0, 0, s2 ), D23 = dir3( 0, s1, s2 ), D123 = dir3( s0, s1, s2 );
            const int W1 = s0 > 0, W2 = s1 > 0, W3 = s2 > 0;
            double F[ 8 ][ B ];
            double A1[ B ], A2[ B ], A3[ B ], A12[ B ], A13[ B ], A23[ B ], A123[ B ];
            bool w1n[ B ], w2n[ B ], w3n[ B ];
            for( int l = 0; l < B; ++l ) {
                const double wl1 = s0 > 0 ? whi[ 0 ][ l ] - c[ 0 ][ l ] : wlo[ 0 ][ l ] + c[ 0 ][ l ];
                const double wl2 = s1 > 0 ? whi[ 1 ][ l ] - c[ 1 ][ l ] : wlo[ 1 ][ l ] + c[ 1 ][ l ];
                const double wl3 = s2 > 0 ? whi[ 2 ][ l ] - c[ 2 ][ l ] : wlo[ 2 ][ l ] + c[ 2 ][ l ];
                const double g1 = G[ D1 ][ l ], g2 = G[ D2 ][ l ], g3 = G[ D3 ][ l ];
                w1n[ l ] = wl1 < g1; w2n[ l ] = wl2 < g2; w3n[ l ] = wl3 < g3;
                const double h1 = std::min( g1, wl1 ), h2 = std::min( g2, wl2 ), h3 = std::min( g3, wl3 );
                const double h12 = G[ D12 ][ l ], h13 = G[ D13 ][ l ], h23 = G[ D23 ][ l ], h123 = G[ D123 ][ l ];
                const double f1 = std::min( std::min( h1, h12 ), std::min( h13, h123 ) );
                const double f2 = std::min( std::min( h2, h12 ), std::min( h23, h123 ) );
                const double f3 = std::min( std::min( h3, h13 ), std::min( h23, h123 ) );
                const double f12 = std::min( std::min( h12, h123 ), f1 + f2 );
                const double f13 = std::min( std::min( h13, h123 ), f1 + f3 );
                const double f23 = std::min( std::min( h23, h123 ), f2 + f3 );
                const double f123 = std::min( std::min( std::min( h123, f12 + f3 ), std::min( f13 + f2, f23 + f1 ) ), 0.5 * ( f12 + f13 + f23 ) );
                ok[ l ] = ok[ l ] && f1 >= 0 && f2 >= 0 && f3 >= 0;
                F[ 0 ][ l ] = 0; F[ 1 ][ l ] = f1; F[ 2 ][ l ] = f2; F[ 3 ][ l ] = f12; F[ 4 ][ l ] = f3; F[ 5 ][ l ] = f13; F[ 6 ][ l ] = f23; F[ 7 ][ l ] = f123;
                const double v1 = f1 + f123 - f12 - f13, v2 = f2 + f123 - f12 - f23, v3 = f3 + f123 - f13 - f23;
                const double q1 = std::max( v1, 0.0 ), q2 = std::max( v2, 0.0 ), q3 = std::max( v3, 0.0 );
                const double u1 = std::max( -v1, 0.0 ), u2 = std::max( -v2, 0.0 ), u3 = std::max( -v3, 0.0 );
                A1[ l ] = ( f12 - f1 ) * ( f13 - f1 ) - 0.5 * u1 * u1;
                A2[ l ] = ( f12 - f2 ) * ( f23 - f2 ) - 0.5 * u2 * u2;
                A3[ l ] = ( f13 - f3 ) * ( f23 - f3 ) - 0.5 * u3 * u3;
                A12[ l ] = r2 * ( ( f1 + f2 - f12 ) * ( f123 - f12 ) - 0.5 * ( q1 * q1 + q2 * q2 ) );
                A13[ l ] = r2 * ( ( f1 + f3 - f13 ) * ( f123 - f13 ) - 0.5 * ( q1 * q1 + q3 * q3 ) );
                A23[ l ] = r2 * ( ( f2 + f3 - f23 ) * ( f123 - f23 ) - 0.5 * ( q2 * q2 + q3 * q3 ) );
                const double T = f12 + f13 + f23 - 2 * f123;
                A123[ l ] = 0.5 * r3 * ( T * T - u1 * u1 - u2 * u2 - u3 * u3 );
                vol[ l ] += ( f1 * A1[ l ] + f2 * A2[ l ] + f3 * A3[ l ] + ( f12 * A12[ l ] + f13 * A13[ l ] + f23 * A23[ l ] ) / r2 + f123 * A123[ l ] / r3 ) / 3;
            }
            // the mixed planes ( 12 per octant, fixed at compile time )
            for( int ea = -1; ea <= 1; ++ea ) for( int eb = -1; eb <= 1; ++eb ) for( int ec = -1; ec <= 1; ++ec ) {
                const int P = ( ea == s0 ) | ( eb == s1 ) << 1 | ( ec == s2 ) << 2, M = ( ea == -s0 ) | ( eb == -s1 ) << 1 | ( ec == -s2 ) << 2;
                if( ! ( P && M ) ) continue;
                const int k = dir3( ea, eb, ec );
                for( int l = 0; l < B; ++l ) ok[ l ] = ok[ l ] && F[ P ][ l ] <= G[ k ][ l ] + tol * ( 1 + F[ P ][ l ] );
            }
            for( int l = 0; l < B; ++l ) {
                wall[ 0 + W1 ][ l ] += w1n[ l ] ? A1[ l ] : 0.0; area[ D1 ][ l ] += w1n[ l ] ? 0.0 : A1[ l ];
                wall[ 2 + W2 ][ l ] += w2n[ l ] ? A2[ l ] : 0.0; area[ D2 ][ l ] += w2n[ l ] ? 0.0 : A2[ l ];
                wall[ 4 + W3 ][ l ] += w3n[ l ] ? A3[ l ] : 0.0; area[ D3 ][ l ] += w3n[ l ] ? 0.0 : A3[ l ];
                area[ D12 ][ l ] += A12[ l ]; area[ D13 ][ l ] += A13[ l ]; area[ D23 ][ l ] += A23[ l ]; area[ D123 ][ l ] += A123[ l ];
            }
        }
    }
};


/// THE OCTANT FORMULA IN asimd: W cells along c ( a, b, c0 .. c0 + W - 1 ), psi from the padded rows ( P = N + 2 per axis, -inf around ).
/// Writes the volumes, the 27 areas ( to say what the stores cost ), returns the lanes the formula takes ( bits )
template<class V>
static unsigned long long oct_simd( const double *pp, int P, int N, int a, int b, int c0, double *vol, double ( *area )[ V::size() ], double tol = 1e-12 ) {
    constexpr int W = V::size();
    const double *r0 = pp + ( SI( a + 1 ) * P + b + 1 ) * P + c0 + 1;
    const V p0 = V( V::load_unaligned( r0 ) );
    V G[ 27 ];
    auto row = [&]( int ea, int eb ) { return pp + ( SI( a + 1 + ea ) * P + b + 1 + eb ) * P + c0 + 1; };
    #define H_OF( ea, eb, ec ) ( V( 0.5 * ( ( ea ) * ( ea ) + ( eb ) * ( eb ) + ( ec ) * ( ec ) ) ) + V( 0.5 ) * ( p0 - V( V::load_unaligned( row( ea, eb ) + ( ec ) ) ) ) )
    for( int k = 0; k < 27; ++k ) { if( k == 13 ) continue; const int ea = k / 9 - 1, eb = k / 3 % 3 - 1, ec = k % 3 - 1; G[ k ] = H_OF( ea, eb, ec ); }
    #undef H_OF
    // the walls
    V cl;
    { alignas( 64 ) double t[ W ]; for( int l = 0; l < W; ++l ) t[ l ] = c0 + l; cl = V( V::load_unaligned( t ) ); }
    const V wlo[ 3 ] = { V( a + 0.5 ), V( b + 0.5 ), cl + V( 0.5 ) }, whi[ 3 ] = { V( N - 0.5 - a ), V( N - 0.5 - b ), V( N - 0.5 ) - cl };
    // the centre, the offsets seen from it
    V c[ 3 ];
    c[ 0 ] = V( 0.5 ) * ( asimd::min( G[ dir3( 1, 0, 0 ) ], whi[ 0 ] ) - asimd::min( G[ dir3( -1, 0, 0 ) ], wlo[ 0 ] ) );
    c[ 1 ] = V( 0.5 ) * ( asimd::min( G[ dir3( 0, 1, 0 ) ], whi[ 1 ] ) - asimd::min( G[ dir3( 0, -1, 0 ) ], wlo[ 1 ] ) );
    c[ 2 ] = V( 0.5 ) * ( asimd::min( G[ dir3( 0, 0, 1 ) ], whi[ 2 ] ) - asimd::min( G[ dir3( 0, 0, -1 ) ], wlo[ 2 ] ) );
    for( int k = 0; k < 27; ++k ) {
        if( k == 13 ) continue;
        const int ea = k / 9 - 1, eb = k / 3 % 3 - 1, ec = k % 3 - 1;
        V s = V( 0.0 );
        if( ea ) s = ea > 0 ? s + c[ 0 ] : s - c[ 0 ];
        if( eb ) s = eb > 0 ? s + c[ 1 ] : s - c[ 1 ];
        if( ec ) s = ec > 0 ? s + c[ 2 ] : s - c[ 2 ];
        G[ k ] = G[ k ] - s;
    }
    V A[ 27 ], vl = V( 0.0 );
    for( int k = 0; k < 27; ++k ) A[ k ] = V( 0.0 );
    unsigned long long ok = ( 1ull << W ) - 1;
    const V r2 = V( std::sqrt( 2.0 ) ), r3 = V( std::sqrt( 3.0 ) ), half = V( 0.5 ), zero = V( 0.0 );
    auto pp_ = [&]( V x ) { return asimd::max( x, zero ); };
    for( int oc = 0; oc < 8; ++oc ) {
        const int s0 = oc & 1 ? 1 : -1, s1 = oc & 2 ? 1 : -1, s2 = oc & 4 ? 1 : -1;
        const int D1 = dir3( s0, 0, 0 ), D2 = dir3( 0, s1, 0 ), D3 = dir3( 0, 0, s2 ), D12 = dir3( s0, s1, 0 ), D13 = dir3( s0, 0, s2 ), D23 = dir3( 0, s1, s2 ), D123 = dir3( s0, s1, s2 );
        const V wl1 = s0 > 0 ? whi[ 0 ] - c[ 0 ] : wlo[ 0 ] + c[ 0 ], wl2 = s1 > 0 ? whi[ 1 ] - c[ 1 ] : wlo[ 1 ] + c[ 1 ], wl3 = s2 > 0 ? whi[ 2 ] - c[ 2 ] : wlo[ 2 ] + c[ 2 ];
        const V h1 = asimd::min( G[ D1 ], wl1 ), h2 = asimd::min( G[ D2 ], wl2 ), h3 = asimd::min( G[ D3 ], wl3 );
        const V h12 = G[ D12 ], h13 = G[ D13 ], h23 = G[ D23 ], h123 = G[ D123 ];
        const V f1 = asimd::min( asimd::min( h1, h12 ), asimd::min( h13, h123 ) );
        const V f2 = asimd::min( asimd::min( h2, h12 ), asimd::min( h23, h123 ) );
        const V f3 = asimd::min( asimd::min( h3, h13 ), asimd::min( h23, h123 ) );
        const V f12 = asimd::min( asimd::min( h12, h123 ), f1 + f2 );
        const V f13 = asimd::min( asimd::min( h13, h123 ), f1 + f3 );
        const V f23 = asimd::min( asimd::min( h23, h123 ), f2 + f3 );
        const V f123 = asimd::min( asimd::min( asimd::min( h123, f12 + f3 ), asimd::min( f13 + f2, f23 + f1 ) ), half * ( f12 + f13 + f23 ) );
        ok &= ~asimd::to_bits( asimd::min( asimd::min( f1, f2 ), f3 ) < zero );
        const V F[ 8 ] = { zero, f1, f2, f12, f3, f13, f23, f123 };
        for( int ea = -1; ea <= 1; ++ea ) for( int eb = -1; eb <= 1; ++eb ) for( int ec = -1; ec <= 1; ++ec ) {
            const int Pm = ( ea == s0 ) | ( eb == s1 ) << 1 | ( ec == s2 ) << 2, M = ( ea == -s0 ) | ( eb == -s1 ) << 1 | ( ec == -s2 ) << 2;
            if( ! ( Pm && M ) ) continue;
            ok &= ~asimd::to_bits( F[ Pm ] > G[ dir3( ea, eb, ec ) ] + V( tol ) * ( V( 1.0 ) + F[ Pm ] ) );
        }
        const V v1 = f1 + f123 - f12 - f13, v2 = f2 + f123 - f12 - f23, v3 = f3 + f123 - f13 - f23;
        const V q1 = pp_( v1 ), q2 = pp_( v2 ), q3 = pp_( v3 ), u1 = pp_( zero - v1 ), u2 = pp_( zero - v2 ), u3 = pp_( zero - v3 );
        const V A1 = ( f12 - f1 ) * ( f13 - f1 ) - half * u1 * u1;
        const V A2 = ( f12 - f2 ) * ( f23 - f2 ) - half * u2 * u2;
        const V A3 = ( f13 - f3 ) * ( f23 - f3 ) - half * u3 * u3;
        const V A12 = r2 * ( ( f1 + f2 - f12 ) * ( f123 - f12 ) - half * ( q1 * q1 + q2 * q2 ) );
        const V A13 = r2 * ( ( f1 + f3 - f13 ) * ( f123 - f13 ) - half * ( q1 * q1 + q3 * q3 ) );
        const V A23 = r2 * ( ( f2 + f3 - f23 ) * ( f123 - f23 ) - half * ( q2 * q2 + q3 * q3 ) );
        const V T = f12 + f13 + f23 - V( 2.0 ) * f123;
        const V A123 = half * r3 * ( T * T - u1 * u1 - u2 * u2 - u3 * u3 );
        vl = vl + ( f1 * A1 + f2 * A2 + f3 * A3 + ( f12 * A12 + f13 * A13 + f23 * A23 ) / r2 + f123 * A123 / r3 ) / V( 3.0 );
        // ( the faces toward a wall: not split out here, the cells inside only are compared )
        A[ D1 ] = A[ D1 ] + A1; A[ D2 ] = A[ D2 ] + A2; A[ D3 ] = A[ D3 ] + A3;
        A[ D12 ] = A[ D12 ] + A12; A[ D13 ] = A[ D13 ] + A13; A[ D23 ] = A[ D23 ] + A23; A[ D123 ] = A[ D123 ] + A123;
    }
    V::store_unaligned( vol, vl );
    for( int k = 0; k < 27; ++k ) V::store_unaligned( area[ k ], A[ k ] );
    return ok;
}

int main( int argc, char **argv ) {
    const int N = std::atoi( argv[ 1 ] );
    const std::string field = argv[ 2 ];
    const int reps = argc > 3 ? std::atoi( argv[ 3 ] ) : 3;
    const SI n = SI( N ) * N * N;
    std::vector<double> psi( n );
    if( field == "smooth" ) {
        const double k = 2 * M_PI / N;
        for( int a = 0; a < N; ++a ) for( int b = 0; b < N; ++b ) for( int c = 0; c < N; ++c )
            psi[ ( SI( a ) * N + b ) * N + c ] = 0.3 * N * ( std::sin( 1.3 * k * a + 0.4 ) * std::cos( 0.9 * k * b ) + 0.7 * std::sin( k * ( b + c ) ) * std::cos( 1.1 * k * a ) ) / ( 2 * M_PI );
    } else {
        FILE *f = std::fopen( field.c_str(), "rb" );
        if( ! f || std::fread( psi.data(), 8, n, f ) != size_t( n ) ) { std::printf( "cannot read %s\n", field.c_str() ); return 1; }
        std::fclose( f );
    }
    // psi padded by one cell of -inf: the offsets toward no seed are +inf
    const int P = N + 2;
    std::vector<double> pp( SI( P ) * P * P, -std::numeric_limits<double>::infinity() );
    for( int a = 0; a < N; ++a ) for( int b = 0; b < N; ++b ) for( int c = 0; c < N; ++c ) pp[ ( SI( a + 1 ) * P + b + 1 ) * P + c + 1 ] = psi[ ( SI( a ) * N + b ) * N + c ];
    auto H_of = [&]( int a, int b, int c, int k ) {
        const int ea = k / 9 - 1, eb = k / 3 % 3 - 1, ec = k % 3 - 1;
        if( k == 13 ) return OCT_INF;
        const double h = 0.5 * ( ea * ea + eb * eb + ec * ec + pp[ ( SI( a + 1 ) * P + b + 1 ) * P + c + 1 ] - pp[ ( SI( a + 1 + ea ) * P + b + 1 + eb ) * P + c + 1 + ec ] );
        return h > OCT_INF ? OCT_INF : h;
    };
    // the scalar formula
    std::vector<double> vs( n );
    std::vector<char> oks( n );
    double ts = 1e300;
    for( int r = 0; r < reps; ++r ) {
        const double t0 = now();
        for( int a = 0; a < N; ++a ) for( int b = 0; b < N; ++b ) for( int c = 0; c < N; ++c ) {
            double H[ 27 ], wlo[ 3 ] = { a + 0.5, b + 0.5, c + 0.5 }, whi[ 3 ] = { N - 0.5 - a, N - 0.5 - b, N - 0.5 - c };
            for( int k = 0; k < 27; ++k ) H[ k ] = H_of( a, b, c, k );
            Cell3Out o;
            oks[ ( SI( a ) * N + b ) * N + c ] = octant_cell( H, wlo, whi, o );
            vs[ ( SI( a ) * N + b ) * N + c ] = o.vol;
        }
        ts = std::min( ts, now() - t0 );
    }
    // the lanes
    constexpr int B = 8;
    std::vector<double> vl( n );
    std::vector<char> okl( n );
    double tl = 1e300;
    Lanes<B> L;
    for( int r = 0; r < reps; ++r ) {
        const double t0 = now();
        for( int a = 0; a < N; ++a ) for( int b = 0; b < N; ++b ) for( int c0 = 0; c0 < N; c0 += B ) {
            for( int l = 0; l < B; ++l ) {
                const int c = std::min( c0 + l, N - 1 );
                for( int k = 0; k < 27; ++k ) L.H[ k ][ l ] = H_of( a, b, c, k );
                L.wlo[ 0 ][ l ] = a + 0.5; L.wlo[ 1 ][ l ] = b + 0.5; L.wlo[ 2 ][ l ] = c + 0.5;
                L.whi[ 0 ][ l ] = N - 0.5 - a; L.whi[ 1 ][ l ] = N - 0.5 - b; L.whi[ 2 ][ l ] = N - 0.5 - c;
            }
            L.run();
            for( int l = 0; l < B && c0 + l < N; ++l ) { const SI i = ( SI( a ) * N + b ) * N + c0 + l; vl[ i ] = L.vol[ l ]; okl[ i ] = L.ok[ l ]; }
        }
        tl = std::min( tl, now() - t0 );
    }
    // asimd
    using V = asimd::SimdVec<double, asimd::SimdSize<double>::value>;
    constexpr int W = V::size();
    std::vector<double> va( n );
    std::vector<char> oka( n );
    double ta = 1e300;
    for( int r = 0; r < reps; ++r ) {
        const double t0 = now();
        alignas( 64 ) double vb[ W ], ab[ 27 ][ W ];
        for( int a = 0; a < N; ++a ) for( int b = 0; b < N; ++b ) for( int c0 = 0; c0 < N; c0 += W ) {
            const unsigned long long ok = oct_simd<V>( pp.data(), P, N, a, b, c0, vb, ab );
            for( int l = 0; l < W && c0 + l < N; ++l ) { const SI i = ( SI( a ) * N + b ) * N + c0 + l; va[ i ] = vb[ l ]; oka[ i ] = ok >> l & 1; }
        }
        ta = std::min( ta, now() - t0 );
    }
    SI samea = 0;
    double dva = 0;
    for( SI i = 0; i < n; ++i ) { samea += oks[ i ] == oka[ i ]; if( oks[ i ] && oka[ i ] ) dva = std::max( dva, std::abs( vs[ i ] - va[ i ] ) ); }
    std::printf( "asimd ( W = %d ): %.1f ns / cell ( x%.2f against the scalar ), the same decisions %.4f %%, max |dvol| %.1e\n", W, 1e9 * ta / n, ts / ta, 100.0 * samea / n, dva );
    SI same = 0, taken = 0;
    double dv = 0;
    for( SI i = 0; i < n; ++i ) { same += oks[ i ] == okl[ i ]; taken += oks[ i ]; if( oks[ i ] && okl[ i ] ) dv = std::max( dv, std::abs( vs[ i ] - vl[ i ] ) ); }
    std::printf( "%s N %d: scalar %.1f ns / cell, lanes of %d %.1f ns / cell ( x%.2f ); taken %.2f %%, the same decisions %.4f %%, max |dvol| %.1e\n",
                 field.c_str(), N, 1e9 * ts / n, B, 1e9 * tl / n, ts / tl, 100.0 * taken / n, 100.0 * same / n, dv );
}
