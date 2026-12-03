// The dedicated grid solver on Na x Nb grids, any sizes, outside Python, for a sanitizer: uniform, image ( stripes on a pixel grid of
// its own ) and gaussian targets.
//   ./rect Na Nb [ n0 ] [ kind: 0 unit, 1 image, 2 gauss, -1 all ] [ sigma of the gaussians ]
// build ( from this folder ):
//   c++ -std=c++23 -O1 -g -fsanitize=address,undefined -I ../../../src/sdot/include -I ../../../../loom/src/loom/include
//       -I ../../../../errand-outputs/caches/loom/ext/eigen-3.4.0 rect.cpp ../gridlin_linear.cpp
//       ../../../../loom/src/loom/cpp/runtime/cpu_thread_pool.cpp -o rect -pthread
#include <sdot/grid/GridNewton2D.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
using namespace sdot;

int main( int argc, char **argv ) {
    const int Na = std::atoi( argv[ 1 ] ), Nb = std::atoi( argv[ 2 ] );
    const int n0 = argc > 3 ? std::atoi( argv[ 3 ] ) : 32, which = argc > 4 ? std::atoi( argv[ 4 ] ) : -1;
    const double h = 1.0 / std::max( Na, Nb ), ox = 0.25, oy = -0.5, Lx = Na * h, Ly = Nb * h;
    const SI n = SI( Na ) * Nb;
    sdot::grid::Options o;
    o.tol_abs = 1e-12; o.tol_rel = 0; o.ctol = 1e-2; o.n0 = n0; o.max_iter = 200; o.cg_rtol = 1e-2; o.conv_threshold = 1e-2;
    // the diracs: a smooth bump of masses
    std::vector<double> nu( n );
    double s = 0;
    for( int a = 0; a < Na; ++a ) for( int b = 0; b < Nb; ++b ) s += nu[ SI( a ) * Nb + b ] = 1 + 0.5 * std::sin( 3.0 * a / Na ) * std::cos( 2.0 * b / Nb );
    for( double &v : nu ) v /= s;
    // an image of 23 x 17 pixels on the box: stripes
    const int nx = 23, ny = 17;
    std::vector<double> dp{ double( nx ), double( ny ) };
    for( int i = 0; i <= nx; ++i ) dp.push_back( ox + Lx * i / nx );
    for( int j = 0; j <= ny; ++j ) dp.push_back( oy + Ly * j / ny );
    for( int i = 0; i < nx; ++i ) for( int j = 0; j < ny; ++j ) dp.push_back( 1 + 0.8 * std::sin( 0.7 * i + 1.3 * j ) );
    // two gaussians
    const double sg = argc > 5 ? std::atof( argv[ 5 ] ) : 0;     // ( a given width for both, else from the box )
    const double gp[ 9 ] = { 2, ox + 0.3 * Lx, oy + 0.4 * Ly, sg ? sg : 0.3 * std::min( Lx, Ly ) + 0.02, 0.6, ox + 0.7 * Lx, oy + 0.6 * Ly, sg ? sg : 0.2 * std::min( Lx, Ly ) + 0.02, 0.4 };
    static const CpuQueue queue;
    int bad = 0;
    for( int kind = 0; kind < 3; ++kind ) {
        if( which >= 0 && kind != which ) continue;
        std::vector<double> w( n ), m( n ), bc( 2 * n );
        double c = 0;
        sdot::grid::Stats st;
        if( kind == 0 )
            st = sdot::grid::solve( queue, Na, Nb, ox, oy, h, []( int, int, double, double, double ) { return sdot::grid::UnitCells{}; },
                                    nu.data(), nullptr, o, w.data(), m.data(), bc.data(), c );
        else if( kind == 1 )
            st = sdot::grid::solve( queue, Na, Nb, ox, oy, h, [&]( int, int, double hl, double blur, double area ) {
                return sdot::grid::ImageCells( nx, ny, dp.data() + 2, dp.data() + 3 + nx, dp.data() + 4 + nx + ny, ox, oy, hl, area, blur ); },
                nu.data(), nullptr, o, w.data(), m.data(), bc.data(), c );
        else
            st = sdot::grid::solve( queue, Na, Nb, ox, oy, h, [&]( int, int, double hl, double blur, double area ) {
                return sdot::grid::GaussCells( int( gp[ 0 ] ), gp + 1, ox, oy, hl, area, blur ); },
                nu.data(), nullptr, o, w.data(), m.data(), bc.data(), c );
        double em = 0, sm = 0;
        for( SI i = 0; i < n; ++i ) { em = std::max( em, std::abs( m[ i ] - nu[ i ] * st.domain_mass ) / nu[ i ] ); sm += m[ i ]; }
        // ( the barycenters inside the box )
        int out = 0;
        for( SI i = 0; i < n; ++i ) out += bc[ 2 * i ] < ox - 1e-12 || bc[ 2 * i ] > ox + Lx + 1e-12 || bc[ 2 * i + 1 ] < oy - 1e-12 || bc[ 2 * i + 1 ] > oy + Ly + 1e-12;
        const bool ok = st.status == 1 && em < 1e-6 && out == 0;
        bad += ! ok;
        std::printf( "%4d x %-4d %-5s status %d, Newton %3d, CG %5d, levels %d, max rel mass err %.2e, sum %.6f, bary out %d, cost %.6e %s\n",
                     Na, Nb, kind == 0 ? "unit" : kind == 1 ? "image" : "gauss", st.status, st.nb_iter, st.lin_nb_iter, st.nb_levels, em, sm, out, c, ok ? "OK" : "BAD" );
    }
    return bad;
}
