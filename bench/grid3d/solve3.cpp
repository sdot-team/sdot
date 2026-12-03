// The 3D grid solver skeleton ( `grid/GridNewton3D.h` ) outside Python: a bump of masses on N^3, the uniform density.
//   ./solve3 N [ n0 ] [ amp ]
// build ( from this folder ):
//   c++ -std=c++23 -O2 -g -I ../../src/sdot/include -I ../../../loom/src/loom/include -I ../../../errand-outputs/caches/loom/ext/eigen-3.4.0
//       solve3.cpp ../linear/gridlin_linear.cpp ../../../loom/src/loom/cpp/runtime/cpu_thread_pool.cpp -o solve3 -pthread
#include <sdot/grid/GridNewton3D.h>
#include <cstdio>
#include <cstdlib>
using namespace sdot;

int main( int argc, char **argv ) {
    const int N = std::atoi( argv[ 1 ] ), n0 = argc > 2 ? std::atoi( argv[ 2 ] ) : 16;
    const double amp = argc > 3 ? std::atof( argv[ 3 ] ) : 1.0;
    const int Ns[ 3 ] = { N, N, N };
    const SI n = SI( N ) * N * N;
    std::vector<double> nu( n );
    double s = 0;
    for( int a = 0; a < N; ++a ) for( int b = 0; b < N; ++b ) for( int c = 0; c < N; ++c ) {
        const double x = ( a + 0.5 ) / N, y = ( b + 0.5 ) / N, z = ( c + 0.5 ) / N;
        s += nu[ ( SI( a ) * N + b ) * N + c ] = std::exp( -( ( x - 0.35 ) * ( x - 0.35 ) + ( y - 0.6 ) * ( y - 0.6 ) + ( z - 0.5 ) * ( z - 0.5 ) ) / 0.08 ) * amp + 0.3;
    }
    for( double &v : nu ) v /= s;
    sdot::grid::Options o;
    o.tol_abs = 0; o.tol_rel = 1e-10; o.ctol = 1e-2; o.n0 = n0; o.max_iter = 100; o.cg_rtol = 1e-3;
    static const CpuQueue queue;
    std::vector<double> w( n ), m( n ), b( 3 * n );
    double c = 0;
    const double o3[ 3 ] = { 0, 0, 0 };
    auto st = sdot::grid::solve3( queue, Ns, o3, 1.0 / N, []( const int *, double, double ) { return sdot::grid::Unit3{}; }, nu.data(), nullptr, o, w.data(), m.data(), b.data(), c );
    double em = 0, sm = 0;
    for( SI i = 0; i < n; ++i ) { em = std::max( em, std::abs( m[ i ] - nu[ i ] ) / nu[ i ] ); sm += m[ i ]; }
    std::printf( "N %d: status %d, Newton %d, backtracks %d, levels %d, max rel mass err %.2e, sum %.12f, cost %.10e, %.2f s ( diag %.2f, lin %.2f )\n",
                 N, st.status, st.nb_iter, st.nb_backtracks, st.nb_levels, em, sm, c, st.t_total, st.t_diag, st.t_lin );
    return st.status != 1;
}
