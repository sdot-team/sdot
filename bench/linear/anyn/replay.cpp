// Replays `SdotPlanNd._build_grid`'s call of the dedicated grid solver ( image target ) outside Python, for a sanitizer:
//   ./replay N dp_N.bin nu_N.bin [ n0 ] [ reps ]        ( inputs from ~/Projects/exp_grid_anyN_dump_case.py )
// build ( from this folder ):
//   c++ -std=c++23 -O1 -g -fsanitize=address,undefined -I ../../../src/sdot/include -I ../../../../loom/src/loom/include -I <eigen>
//       replay.cpp ../gridlin_linear.cpp ../../../../loom/src/loom/cpp/runtime/cpu_thread_pool.cpp -o replay -pthread
#include <sdot/grid/GridNewton2D.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
using namespace sdot;

static std::vector<double> read_all( const char *name ) {
    FILE *f = std::fopen( name, "rb" );
    std::vector<double> v;
    if ( ! f ) return v;
    double x;
    while ( std::fread( &x, 8, 1, f ) == 1 ) v.push_back( x );
    std::fclose( f );
    return v;
}

int main( int argc, char **argv ) {
    const int N = std::atoi( argv[ 1 ] );
    const std::vector<double> dp = read_all( argv[ 2 ] );
    std::vector<double> nu = read_all( argv[ 3 ] );
    const int n0 = argc > 4 ? std::atoi( argv[ 4 ] ) : N, reps = argc > 5 ? std::atoi( argv[ 5 ] ) : 1;
    const double ox = 0, oy = 0, h = 1.0 / N;
    sdot::grid::Options o;
    o.tol_abs = 1e-12; o.tol_rel = 0; o.ctol = 1e-2; o.n0 = n0; o.max_iter = 100; o.cg_rtol = 1e-2; o.conv_threshold = 1e-2;
    double s = 0; for ( double v : nu ) s += v; for ( double &v : nu ) v /= s;
    const SI n = SI( N ) * N;
    static const CpuQueue queue;
    for ( int r = 0; r < reps; ++r ) {
        std::vector<double> w( n ), m( n ), b( 2 * n );
        double c = 0;
        auto st = sdot::grid::solve( queue, N, ox, oy, h,
            [&]( int, int, double hl, double blur, double area ) { const int nx = int( dp[ 0 ] ), ny = int( dp[ 1 ] );
                return sdot::grid::ImageCells( nx, ny, dp.data() + 2, dp.data() + 3 + nx, dp.data() + 4 + nx + ny, ox, oy, hl, area, blur ); },
            nu.data(), nullptr, o, w.data(), m.data(), b.data(), c );
        std::printf( "rep %d: status %d, Newton %d, CG %d, residual %.3e\n", r, st.status, st.nb_iter, st.lin_nb_iter, st.residual );
    }
    return 0;
}
