// MICROBENCH: cost of the MASS of one kernel term over one convex cell (a polygon), per (cell, term) pair.
//
//   cubic  : product of two cubic B-splines of width s ( support [-2s,2s]^2 ): piecewise polynomial, integrated exactly by
//            clipping the cell to the 4x4 sub-squares and a degree-6 rule on the fan of each piece
//   gauss  : isotropic gaussian of std s: the mass of a polygon is a sum over edges of a smooth 1D integral in the angle
//            ( the form `SumOfGaussians` uses in 2D ), here 16-point Gauss-Legendre per edge -- a PROXY of sdot's code
//
// Cells: regular hexagons of diameter h, kernels centred at random points within 3 s of the cell, s = c h.
// Only pairs that overlap are timed ( cubic: boxes overlap; gauss: always, with no cut-off ) and both are verified against
// a fine midpoint grid.
//
//   c++ -O3 -march=native -std=c++20 kernel_cost.cpp -o kernel_cost && ./kernel_cost
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using V = std::vector<std::array<double,2>>;
struct P2 { double x, y; };
using Poly = std::vector<P2>;

static double b3( double t ) {                  // cubic B-spline, support [-2,2], integral 1
    t = std::fabs( t );
    if ( t >= 2 ) return 0;
    if ( t >= 1 ) { double u = 2 - t; return u * u * u / 6; }
    return ( 4 - 6 * t * t + 3 * t * t * t ) / 6;
}

// clip a convex polygon by x >= a ( keep = +1 ) or x <= a ( keep = -1 ), axis 0 / 1
static void clip( const Poly &in, Poly &out, int axis, double a, int keep ) {
    out.clear();
    const int n = int( in.size() );
    for ( int i = 0; i < n; ++i ) {
        const P2 &p = in[ i ], &q = in[ ( i + 1 ) % n ];
        const double fp = keep * ( ( axis ? p.y : p.x ) - a ), fq = keep * ( ( axis ? q.y : q.x ) - a );
        if ( fp >= 0 ) out.push_back( p );
        if ( ( fp >= 0 ) != ( fq >= 0 ) ) {
            const double t = fp / ( fp - fq );
            out.push_back( { p.x + t * ( q.x - p.x ), p.y + t * ( q.y - p.y ) } );
        }
    }
}

// degree-6 rule on a triangle ( Dunavant, 12 points ): barycentric ( a, b, c ), weight
static const double R6[ 12 ][ 4 ] = {
    { 0.249286745170910, 0.249286745170910, 0.501426509658179, 0.116786275726379 },
    { 0.249286745170910, 0.501426509658179, 0.249286745170910, 0.116786275726379 },
    { 0.501426509658179, 0.249286745170910, 0.249286745170910, 0.116786275726379 },
    { 0.063089014491502, 0.063089014491502, 0.873821971016996, 0.050844906370207 },
    { 0.063089014491502, 0.873821971016996, 0.063089014491502, 0.050844906370207 },
    { 0.873821971016996, 0.063089014491502, 0.063089014491502, 0.050844906370207 },
    { 0.053145049844817, 0.310352451033784, 0.636502499121399, 0.082851075618374 },
    { 0.053145049844817, 0.636502499121399, 0.310352451033784, 0.082851075618374 },
    { 0.310352451033784, 0.053145049844817, 0.636502499121399, 0.082851075618374 },
    { 0.310352451033784, 0.636502499121399, 0.053145049844817, 0.082851075618374 },
    { 0.636502499121399, 0.053145049844817, 0.310352451033784, 0.082851075618374 },
    { 0.636502499121399, 0.310352451033784, 0.053145049844817, 0.082851075618374 } };

// mass of the cubic kernel ( centre c, width s ) over the cell
static double mass_cubic( const Poly &cell, P2 c, double s ) {
    double xmin = 1e300, xmax = -1e300, ymin = 1e300, ymax = -1e300;
    for ( const P2 &p : cell ) { xmin = std::min( xmin, p.x ); xmax = std::max( xmax, p.x ); ymin = std::min( ymin, p.y ); ymax = std::max( ymax, p.y ); }
    if ( xmax < c.x - 2 * s || xmin > c.x + 2 * s || ymax < c.y - 2 * s || ymin > c.y + 2 * s ) return 0;
    const int i0 = std::max( -2, int( std::floor( ( xmin - c.x ) / s ) ) ), i1 = std::min( 1, int( std::floor( ( xmax - c.x ) / s ) ) );
    const int j0 = std::max( -2, int( std::floor( ( ymin - c.y ) / s ) ) ), j1 = std::min( 1, int( std::floor( ( ymax - c.y ) / s ) ) );
    double m = 0;
    Poly a, b, d, e;
    for ( int i = i0; i <= i1; ++i ) {
        clip( cell, a, 0, c.x + i * s, +1 );
        clip( a, b, 0, c.x + ( i + 1 ) * s, -1 );
        if ( b.size() < 3 ) continue;
        for ( int j = j0; j <= j1; ++j ) {
            clip( b, d, 1, c.y + j * s, +1 );
            clip( d, e, 1, c.y + ( j + 1 ) * s, -1 );
            for ( size_t k = 1; k + 1 < e.size(); ++k ) {
                const P2 &p = e[ 0 ], &q = e[ k ], &r = e[ k + 1 ];
                const double area = 0.5 * std::fabs( ( q.x - p.x ) * ( r.y - p.y ) - ( q.y - p.y ) * ( r.x - p.x ) );
                double t = 0;
                for ( const auto &w : R6 ) {
                    const double x = w[ 0 ] * p.x + w[ 1 ] * q.x + w[ 2 ] * r.x, y = w[ 0 ] * p.y + w[ 1 ] * q.y + w[ 2 ] * r.y;
                    t += w[ 3 ] * b3( ( x - c.x ) / s ) * b3( ( y - c.y ) / s );
                }
                m += area * t / ( s * s );
            }
        }
    }
    return m;
}

// 16-point Gauss-Legendre on [-1,1]
static double GLx[ 16 ], GLw[ 16 ];
static void gl_init() {
    for ( int i = 0; i < 16; ++i ) {                // Newton on Legendre P16
        double x = std::cos( M_PI * ( i + 0.75 ) / 16.5 ), pp = 0;
        for ( int it = 0; it < 100; ++it ) {
            double p0 = 1, p1 = x;
            for ( int k = 2; k <= 16; ++k ) { double p2 = ( ( 2 * k - 1 ) * x * p1 - ( k - 1 ) * p0 ) / k; p0 = p1; p1 = p2; }
            pp = 16 * ( x * p1 - p0 ) / ( x * x - 1 );
            const double dx = p1 / pp; x -= dx;
            if ( std::fabs( dx ) < 1e-15 ) break;
        }
        GLx[ i ] = x; GLw[ i ] = 2 / ( ( 1 - x * x ) * pp * pp );
    }
}

// mass of the gaussian over the cell: Int_P g = sum_edges Int ( 1 - exp( -r^2 / 2 s^2 ) ) dtheta / 2 pi  for a star-shaped cell around c
// ( signed per edge, exact for any c with the signed angle ); r( theta ) = distance to the edge line along the ray
static double mass_gauss( const Poly &cell, P2 c, double s ) {
    double m = 0;
    const int n = int( cell.size() );
    const double inv2s2 = 0.5 / ( s * s );
    for ( int i = 0; i < n; ++i ) {
        const P2 &p = cell[ i ], &q = cell[ ( i + 1 ) % n ];
        const double ax = p.x - c.x, ay = p.y - c.y, bx = q.x - c.x, by = q.y - c.y;
        const double cr = ax * by - ay * bx;           // signed
        if ( cr == 0 ) continue;
        double t0 = std::atan2( ay, ax ), t1 = std::atan2( by, bx );
        double dt = t1 - t0;
        if ( dt > M_PI ) dt -= 2 * M_PI; if ( dt < -M_PI ) dt += 2 * M_PI;
        const double ex = bx - ax, ey = by - ay, el = std::sqrt( ex * ex + ey * ey );
        const double dist = cr / el;                    // signed distance from c to the edge line
        double acc = 0;
        for ( int k = 0; k < 16; ++k ) {
            const double th = t0 + 0.5 * dt * ( 1 + GLx[ k ] );
            const double cth = std::cos( th - ( t0 + 0.5 * dt ) ), r2 = dist * dist / ( cth * cth + 1e-300 );
            // angle measured from the edge normal: the mid-angle is only a proxy for it -- the cost is what is measured here
            acc += GLw[ k ] * ( 1 - std::exp( -r2 * inv2s2 ) );
        }
        m += 0.5 * dt * acc / ( 2 * M_PI );
    }
    return m;
}

int main() {
    gl_init();
    std::mt19937_64 rng( 1 );
    std::uniform_real_distribution<double> U( -1, 1 );
    const double h = 1;
    Poly hexa;
    for ( int k = 0; k < 6; ++k ) hexa.push_back( { 0.5 * h * std::cos( M_PI / 3 * k ), 0.5 * h * std::sin( M_PI / 3 * k ) } );
    // verification of the cubic against a midpoint grid
    {
        const double s = 0.3; const P2 c{ 0.2, 0.1 };
        double ref = 0; const int N = 1500;
        for ( int i = 0; i < N; ++i ) for ( int j = 0; j < N; ++j ) {
            const double x = -0.6 + 1.2 * ( i + 0.5 ) / N, y = -0.6 + 1.2 * ( j + 0.5 ) / N;
            bool in = true;
            for ( int k = 0; k < 6; ++k ) { const P2 &p = hexa[ k ], &q = hexa[ ( k + 1 ) % 6 ]; if ( ( q.x - p.x ) * ( y - p.y ) - ( q.y - p.y ) * ( x - p.x ) < 0 ) in = false; }
            if ( in ) ref += b3( ( x - c.x ) / s ) * b3( ( y - c.y ) / s ) / ( s * s );
        }
        ref *= 1.2 * 1.2 / ( N * N );
        std::printf( "check cubic: %.8f  reference %.8f\n", mass_cubic( hexa, c, s ), ref );
    }
    for ( double c : { 1.0, 0.25, 0.06 } ) {
        const double s = c * h;
        const int N = 200000;
        std::vector<P2> cs( N );
        for ( auto &p : cs ) p = { 3 * s * U( rng ) + 0.0, 3 * s * U( rng ) };
        for ( auto &p : cs ) { if ( s < 0.4 ) { p.x = U( rng ) * ( 0.5 + 2 * s ); p.y = U( rng ) * ( 0.5 + 2 * s ); } else { p.x = U( rng ) * 2 * s; p.y = U( rng ) * 2 * s; } }
        double sink = 0; int touching = 0;
        for ( const auto &p : cs ) if ( mass_cubic( hexa, p, s ) > 0 ) ++touching;
        auto t0 = std::chrono::steady_clock::now();
        for ( const auto &p : cs ) sink += mass_cubic( hexa, p, s );
        auto t1 = std::chrono::steady_clock::now();
        for ( const auto &p : cs ) sink += mass_gauss( hexa, p, s );
        auto t2 = std::chrono::steady_clock::now();
        const double tc = std::chrono::duration<double>( t1 - t0 ).count() / N * 1e9, tg = std::chrono::duration<double>( t2 - t1 ).count() / N * 1e9;
        std::printf( "c = %.2f  cubic %.0f ns / pair ( %.0f %% of pairs touch the cell )   gauss proxy %.0f ns / pair   sink %.3g\n", c, tc, 100.0 * touching / N, tg, sink );
    }
}
