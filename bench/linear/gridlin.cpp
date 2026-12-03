// The linear solvers timed on the systems of the grid solver's Newton ( GridNewton2D.h, dumped by `SDOT_GRID_LIN_DUMP`,
// ~/Projects/exp_gridlin_dump.py ), each in the most optimized code at hand:
//   tent     the grid solver's own: `TensorPrecond` + `pcg_fused` of GridNewton2D.h, the operator rebuilt from the file
//   amg      sdot's `Multigrid.h` ( classical: PMIS + ext+i, Chebyshev, outer CG, hierarchy reused 4 solves ), as linref.cpp
//   jacobi   CG + D^-1 on the CSR, fused loops
//   boxmg    black-box structured multigrid ( Dendy ), V( 1, 1 ) + CG, any N ( see `BoxMG` )
//   spread   MPCG ( last block kept ) on the x / y line-filter bank: D^-1 r, then one sweep in t of Strang steps
//            x( tau / 2 ) y( tau ) x( tau / 2 ) of ( I + tau L_dir / c )^-1, c = median of the diagonal, scales of ratio 16 in t
//            from 16 x the smallest useful one ( ~/Projects/exp_spread_rapport.md, rounds 4-5 ); couplings off the axes lumped
//            on an L-shaped path
//   ./gridlin <method> <rtol> <reps> files... [ threads are SDOT_NB_THREADS ]
// prints one JSON line: total time of the sequence ( best of reps ), setup part, iterations, worst true relative residual.
// build ( from this folder ):
//   c++ -std=c++23 -O3 -march=native -fno-math-errno -I ../../src/sdot/include -I ../../../loom/src/loom/include -I <eigen>
//       gridlin.cpp gridlin_linear.cpp ../../../loom/src/loom/cpp/runtime/cpu_thread_pool.cpp -o gridlin -pthread
#include <sdot/grid/GridNewton2D.h>
#include <sdot/sdotplan/Linear.h>                   // ( Linear.cpp in its own unit, gridlin_linear.cpp: its `now` clashes with Sweep.h )
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace sdot;
using sdot::sdotplan::Laplacian;
using Clock = std::chrono::steady_clock;
static double now_s() { return std::chrono::duration<double>( Clock::now().time_since_epoch() ).count(); }

static bool load( const char *name, Laplacian &L, std::vector<double> &b ) {
    FILE *f = std::fopen( name, "rb" );
    if ( ! f ) return false;
    SI head[ 3 ];
    if ( std::fread( head, 8, 3, f ) != 3 || head[ 2 ] != 4 ) { std::fclose( f ); return false; }
    const SI n = head[ 0 ], nnz = head[ 1 ];
    L.n = n; L.row.resize( n + 1 ); L.col.resize( nnz ); L.c.resize( nnz ); L.dia.resize( n ); b.resize( n );
    std::vector<std::uint32_t> col( nnz );
    bool ok = std::fread( L.row.data(), 8, n + 1, f ) == size_t( n + 1 ) && std::fread( col.data(), 4, nnz, f ) == size_t( nnz )
           && std::fread( L.c.data(), 8, nnz, f ) == size_t( nnz ) && std::fread( L.dia.data(), 8, n, f ) == size_t( n )
           && std::fread( b.data(), 8, n, f ) == size_t( n );
    for ( SI e = 0; e < nnz; ++e ) L.col[ e ] = col[ e ];
    std::fclose( f );
    return ok;
}

static double true_residual( const Laplacian &L, const std::vector<double> &b, const std::vector<double> &x ) {
    double rr = 0, bb = 0, mb = 0;
    for ( SI i = 0; i < L.n; ++i ) mb += b[ i ];
    mb /= double( L.n );
    for ( SI i = 0; i < L.n; ++i ) {
        double s = L.dia[ i ] * x[ i ];
        for ( SI e = L.row[ i ]; e < L.row[ i + 1 ]; ++e ) s -= L.c[ e ] * x[ L.col[ e ] ];
        const double r = ( b[ i ] - mb ) - s;
        rr += r * r; bb += ( b[ i ] - mb ) * ( b[ i ] - mb );
    }
    return std::sqrt( rr / bb );
}

// ------------------------------------------------------------------------------------------------ tent: the grid solver's own
struct FakeEv {                                          // what `grid::Operator::bind` reads
    struct Extra { int i, j; grid::T w; };
    int N = 0, Na = 0, Nb = 0;                           // ( square: Na = Nb = N )
    grid::NoInitVector<grid::T> W;
    std::vector<Extra> extras;
};

static void to_grid( const Laplacian &L, FakeEv &ev ) {
    const int N = int( std::lround( std::sqrt( double( L.n ) ) ) ), P = N + 2, PP = P * P;
    ev.N = ev.Na = ev.Nb = N; ev.W.assign( size_t( 8 ) * PP, 0 ); ev.extras.clear();
    for ( int a = 0; a < N; ++a ) for ( int b = 0; b < N; ++b ) {
        const SI i = SI( a ) * N + b;
        for ( SI e = L.row[ i ]; e < L.row[ i + 1 ]; ++e ) {
            const int j = int( L.col[ e ] ), da = j / N - a, db = j % N - b;
            int k = -1;
            if ( std::abs( da ) <= 1 && std::abs( db ) <= 1 ) for ( int q = 0; q < 8; ++q ) if ( grid::T1::off_x[ q ] == da && grid::T1::off_y[ q ] == db ) k = q;
            if ( k >= 0 ) ev.W[ size_t( k ) * PP + ( a + 1 ) * P + b + 1 ] = L.c[ e ];
            else ev.extras.push_back( { int( i ), j, L.c[ e ] } );
        }
    }
}

// ------------------------------------------------------------------------------------------------ jacobi
static int pcg_jacobi( const Laplacian &L, const std::vector<double> &b0, std::vector<double> &x, double rtol, const grid::Par &par ) {
    const SI n = L.n;
    std::vector<double> b( b0 ), r( n ), z( n ), p( n ), q( n );
    double mb = 0; for ( SI i = 0; i < n; ++i ) mb += b[ i ]; mb /= double( n );
    for ( SI i = 0; i < n; ++i ) b[ i ] -= mb;
    x.assign( n, 0 ); r = b;
    auto dot = [&]( const std::vector<double> &u, const std::vector<double> &v ) {
        return par.template sum<double>( int( n / 1024 + 1 ), n, [&]( int c0, int c1 ) {
            double s = 0; for ( SI i = SI( c0 ) * 1024; i < std::min( n, SI( c1 ) * 1024 ); ++i ) s += u[ i ] * v[ i ]; return s; } );
    };
    const double nb = std::sqrt( dot( b, b ) );
    for ( SI i = 0; i < n; ++i ) z[ i ] = r[ i ] / L.dia[ i ];
    p = z;
    double rz = dot( r, z );
    int it = 0;
    for ( ; it < 100000; ++it ) {
        par.slices( int( n / 1024 + 1 ), n * 10, [&]( int c0, int c1, int ) {
            for ( SI i = SI( c0 ) * 1024; i < std::min( n, SI( c1 ) * 1024 ); ++i ) {
                double s = L.dia[ i ] * p[ i ];
                for ( SI e = L.row[ i ]; e < L.row[ i + 1 ]; ++e ) s -= L.c[ e ] * p[ L.col[ e ] ];
                q[ i ] = s;
            }
        } );
        const double al = rz / dot( p, q );
        for ( SI i = 0; i < n; ++i ) { x[ i ] += al * p[ i ]; r[ i ] -= al * q[ i ]; }
        if ( std::sqrt( dot( r, r ) ) < rtol * nb ) { ++it; break; }
        for ( SI i = 0; i < n; ++i ) z[ i ] = r[ i ] / L.dia[ i ];
        const double rz2 = dot( r, z );
        for ( SI i = 0; i < n; ++i ) p[ i ] = z[ i ] + rz2 / rz * p[ i ];
        rz = rz2;
    }
    return it;
}

// ------------------------------------------------------------------------------------------------ spread
struct Spread {
    int N = 0, K = 0;
    double cb = 1;
    std::vector<double> cx, cy, T;                       // cx[ a * N + b ]: ( a, b ) - ( a + 1, b ); cy[ a * N + b ]: ( a, b ) - ( a, b + 1 )
    std::vector<double> scratch;                         // per thread: Thomas coefficients
    grid::Par par;

    void build( const Laplacian &L, const grid::Par &par_ ) {
        par = par_;
        N = int( std::lround( std::sqrt( double( L.n ) ) ) );
        const SI n = L.n;
        cx.assign( n, 0 ); cy.assign( n, 0 );
        for ( SI i = 0; i < n; ++i ) {
            const int a = int( i / N ), b = int( i % N );
            for ( SI e = L.row[ i ]; e < L.row[ i + 1 ]; ++e ) {
                const SI j = L.col[ e ];
                if ( j < i ) continue;                    // ( each pair once, from its first cell in C order )
                int da = int( j / N ) - a, db = int( j % N ) - b;
                const double w = L.c[ e ];
                // oriented: da > 0, or da == 0 and db > 0 ( j > i gives it )
                if ( da == 0 ) { for ( int s = 0; s < db; ++s ) cy[ SI( a ) * N + b + s ] += w * db; continue; }
                if ( db == 0 ) { for ( int s = 0; s < da; ++s ) cx[ SI( a + s ) * N + b ] += w * da; continue; }
                const double k2 = double( da * da + db * db ), wx = w * da * da / k2 * da, wy = w * db * db / k2 * std::abs( db );
                for ( int s = 0; s < da; ++s ) cx[ SI( a + s ) * N + b ] += wx;
                if ( db > 0 ) for ( int s = 0; s < db; ++s ) cy[ SI( a + da ) * N + b + s ] += wy;
                else for ( int s = 1; s <= -db; ++s ) cy[ SI( a + da ) * N + b - s ] += wy;
            }
        }
        std::vector<double> d( L.dia.begin(), L.dia.end() );
        std::nth_element( d.begin(), d.begin() + n / 2, d.end() );
        cb = d[ n / 2 ];
        double dmax = 0, dmin = 1e300;
        for ( SI i = 0; i < n; ++i ) { dmax = std::max( dmax, L.dia[ i ] ); if ( L.dia[ i ] > 0 ) dmin = std::min( dmin, L.dia[ i ] ); }
        for ( SI i = 0; i < n; ++i ) { cx[ i ] /= cb; cy[ i ] /= cb; }
        const double smin = 4 * std::sqrt( cb / ( 2 * dmax ) ), smax = 2 * N * std::sqrt( cb / dmin );
        T.clear();
        for ( double s = smin; ; s *= 4 ) { T.push_back( s * s ); if ( s >= smax ) break; }
        K = int( T.size() ) + 1;
        scratch.assign( size_t( std::max( par.nt, 1 ) ) * 2 * size_t( N ) * 16, 0 );
    }

    // ( I + tau Lx )^-1 v along the columns: recursion over a, vectorized over b
    void solve_x( double tau, double *v ) const {
        par.slices( N, SI( N ) * N * 4, [&]( int b0, int b1, int t ) {
            std::vector<double> cp( size_t( N ) * ( b1 - b0 ) );
            const int w = b1 - b0;
            for ( int a = 0; a < N; ++a ) {
                const double *cxa = &cx[ SI( a ) * N + b0 ], *cxm = a ? &cx[ SI( a - 1 ) * N + b0 ] : nullptr;
                double *va = v + SI( a ) * N + b0, *vm = a ? v + SI( a - 1 ) * N + b0 : nullptr, *cpa = &cp[ size_t( a ) * w ], *cpm = a ? &cp[ size_t( a - 1 ) * w ] : nullptr;
                #pragma omp simd
                for ( int q = 0; q < w; ++q ) {
                    const double up = a < N - 1 ? tau * cxa[ q ] : 0, dn = a ? tau * cxm[ q ] : 0;
                    const double den = 1 + up + dn + ( a ? dn * cpm[ q ] : 0 );       // ( cp = -up / den < 0: b - a c' with a = -dn )
                    cpa[ q ] = -up / den;
                    va[ q ] = ( va[ q ] + ( a ? dn * vm[ q ] : 0 ) ) / den;
                }
            }
            for ( int a = N - 2; a >= 0; --a ) {
                double *va = v + SI( a ) * N + b0;
                const double *vp = v + SI( a + 1 ) * N + b0, *cpa = &cp[ size_t( a ) * w ];
                #pragma omp simd
                for ( int q = 0; q < w; ++q ) va[ q ] -= cpa[ q ] * vp[ q ];
            }
            (void) t;
        } );
    }
    // ( I + tau Ly )^-1 v along the rows: tiles of 16 rows transposed, recursion over b vectorized over the tile
    void solve_y( double tau, double *v ) const {
        const int TL = 16, nt = ( N + TL - 1 ) / TL;
        par.slices( nt, SI( N ) * N * 4, [&]( int t0, int t1, int ) {
            std::vector<double> tv( size_t( N ) * TL ), tc( size_t( N ) * TL ), tcp( size_t( N ) * TL );
            for ( int tile = t0; tile < t1; ++tile ) {
                const int a0 = tile * TL, h = std::min( TL, N - a0 );
                for ( int r = 0; r < h; ++r ) for ( int b = 0; b < N; ++b ) { tv[ size_t( b ) * TL + r ] = v[ SI( a0 + r ) * N + b ]; tc[ size_t( b ) * TL + r ] = cy[ SI( a0 + r ) * N + b ]; }
                for ( int b = 0; b < N; ++b ) {
                    double *vb = &tv[ size_t( b ) * TL ], *cpb = &tcp[ size_t( b ) * TL ];
                    const double *cb_ = &tc[ size_t( b ) * TL ], *cm = b ? &tc[ size_t( b - 1 ) * TL ] : nullptr, *vm = b ? &tv[ size_t( b - 1 ) * TL ] : nullptr, *cpm = b ? &tcp[ size_t( b - 1 ) * TL ] : nullptr;
                    #pragma omp simd
                    for ( int r = 0; r < TL; ++r ) {
                        const double up = b < N - 1 ? tau * cb_[ r ] : 0, dn = b ? tau * cm[ r ] : 0;
                        const double den = 1 + up + dn + ( b ? dn * cpm[ r ] : 0 );
                        cpb[ r ] = -up / den;
                        vb[ r ] = ( vb[ r ] + ( b ? dn * vm[ r ] : 0 ) ) / den;
                    }
                }
                for ( int b = N - 2; b >= 0; --b ) {
                    double *vb = &tv[ size_t( b ) * TL ];
                    const double *vp = &tv[ size_t( b + 1 ) * TL ], *cpb = &tcp[ size_t( b ) * TL ];
                    #pragma omp simd
                    for ( int r = 0; r < TL; ++r ) vb[ r ] -= cpb[ r ] * vp[ r ];
                }
                for ( int r = 0; r < h; ++r ) for ( int b = 0; b < N; ++b ) v[ SI( a0 + r ) * N + b ] = tv[ size_t( b ) * TL + r ];
            }
        } );
    }

    /// Z[ k ] ( k = 0 .. K - 1, each of size n ): D^-1 r, then the sweep
    void bank( const Laplacian &L, const double *r, double *Z ) const {
        const SI n = L.n;
        double *z0 = Z;
        par.slices( int( n / 4096 + 1 ), n * 3, [&]( int c0, int c1, int ) {
            for ( SI i = SI( c0 ) * 4096; i < std::min( n, SI( c1 ) * 4096 ); ++i ) { z0[ i ] = r[ i ] / L.dia[ i ]; Z[ n + i ] = r[ i ] / cb; }
        } );
        double tp = 0;
        for ( int k = 0; k + 1 < K; ++k ) {
            double *v = Z + SI( k + 1 ) * n;
            if ( k ) std::memcpy( v, v - n, n * sizeof( double ) );
            const double tau = T[ k ] - tp; tp = T[ k ];
            solve_x( tau / 2, v ); solve_y( tau, v ); solve_x( tau / 2, v );
        }
    }
};

/// MPCG, the block of the last iteration kept ( H-orthonormal ), K directions per iteration
static int mpcg_spread( const Laplacian &L, const Spread &S, const std::vector<double> &b0, std::vector<double> &x, double rtol, const grid::Par &par ) {
    const SI n = L.n;
    const int K = S.K;
    std::vector<double> b( b0 );
    double mb = 0; for ( SI i = 0; i < n; ++i ) mb += b[ i ]; mb /= double( n );
    for ( SI i = 0; i < n; ++i ) b[ i ] -= mb;
    x.assign( n, 0 );
    std::vector<double> r( b ), Z( size_t( K ) * n ), HZ( size_t( K ) * n ), P( size_t( K ) * n ), HP( size_t( K ) * n );
    int m = 0;                                           // columns of the kept block
    const int NB = int( n / 2048 + 1 );
    auto rows = [&]( int c0, int c1 ) { return std::pair<SI,SI>( SI( c0 ) * 2048, std::min( n, SI( c1 ) * 2048 ) ); };
    auto norm = [&]( const double *u ) { return std::sqrt( par.template sum<double>( NB, n, [&]( int c0, int c1 ) { auto [ i0, i1 ] = rows( c0, c1 ); double s = 0; for ( SI i = i0; i < i1; ++i ) s += u[ i ] * u[ i ]; return s; } ) ); };
    const double nb = norm( b.data() );
    // small dense helpers
    auto gram = [&]( const double *A, int na, const double *B, int nbk, std::vector<double> &G ) {   // G = A^T B ( na x nbk )
        G.assign( size_t( na ) * nbk, 0 );
        std::vector<std::vector<double>> parts( std::max( par.nt, 1 ), std::vector<double>( size_t( na ) * nbk, 0 ) );
        par.slices( NB, n * ( na + nbk ), [&]( int c0, int c1, int t ) {
            auto [ i0, i1 ] = rows( c0, c1 );
            double *g = parts[ t ].data();
            for ( int p = 0; p < na; ++p ) for ( int q = 0; q < nbk; ++q ) {
                const double *u = A + SI( p ) * n, *v = B + SI( q ) * n;
                double s = 0;
                #pragma omp simd reduction( +: s )
                for ( SI i = i0; i < i1; ++i ) s += u[ i ] * v[ i ];
                g[ p * nbk + q ] += s;
            }
        } );
        for ( auto &pt : parts ) for ( size_t k = 0; k < G.size(); ++k ) G[ k ] += pt[ k ];
    };
    auto combine = [&]( double *out, const double *A, int na, const std::vector<double> &C, int nc, double sign ) {   // out[ q ] += sign sum_p A[ p ] C[ p, q ]
        par.slices( NB, n * ( na + nc ), [&]( int c0, int c1, int ) {
            auto [ i0, i1 ] = rows( c0, c1 );
            for ( int q = 0; q < nc; ++q ) {
                double *o = out + SI( q ) * n;
                for ( int p = 0; p < na; ++p ) {
                    const double c = sign * C[ size_t( p ) * nc + q ];
                    const double *a = A + SI( p ) * n;
                    #pragma omp simd
                    for ( SI i = i0; i < i1; ++i ) o[ i ] += c * a[ i ];
                }
            }
        } );
    };
    auto matvecs = [&]( const double *V, double *HV, int nv ) {
        par.slices( NB, n * ( 10 + 2 * nv ), [&]( int c0, int c1, int ) {
            auto [ i0, i1 ] = rows( c0, c1 );
            for ( SI i = i0; i < i1; ++i ) {
                const SI e0 = L.row[ i ], e1 = L.row[ i + 1 ];
                for ( int k = 0; k < nv; ++k ) {
                    const double *v = V + SI( k ) * n;
                    double s = L.dia[ i ] * v[ i ];
                    for ( SI e = e0; e < e1; ++e ) s -= L.c[ e ] * v[ L.col[ e ] ];
                    HV[ SI( k ) * n + i ] = s;
                }
            }
        } );
    };
    std::vector<double> G, C, ev( K ), U;
    int it = 0;
    for ( ; it < 10000; ++it ) {
        S.bank( L, r.data(), Z.data() );
        // zero mean
        for ( int k = 0; k < K; ++k ) { double *z = Z.data() + SI( k ) * n; double s = 0; for ( SI i = 0; i < n; ++i ) s += z[ i ]; s /= double( n ); for ( SI i = 0; i < n; ++i ) z[ i ] -= s; }
        matvecs( Z.data(), HZ.data(), K );
        if ( m ) for ( int pass = 0; pass < 2; ++pass ) {   // against the kept block, twice: Z -= P ( HP^T Z ), HZ -= HP ( HP^T Z )
            gram( HP.data(), m, Z.data(), K, C );
            combine( Z.data(), P.data(), m, C, K, -1 ); combine( HZ.data(), HP.data(), m, C, K, -1 );
        }
        gram( Z.data(), K, HZ.data(), K, G );
        for ( int p = 0; p < K; ++p ) for ( int q = 0; q < p; ++q ) G[ p * K + q ] = G[ q * K + p ] = 0.5 * ( G[ p * K + q ] + G[ q * K + p ] );
        // eigen ( Jacobi rotations ) of the K x K Gram, then P = Z U L^-1/2 on the kept eigenvalues
        U.assign( size_t( K ) * K, 0 ); for ( int p = 0; p < K; ++p ) U[ p * K + p ] = 1;
        std::vector<double> A( G );
        for ( int sweep = 0; sweep < 30; ++sweep ) {
            double off = 0; for ( int p = 0; p < K; ++p ) for ( int q = p + 1; q < K; ++q ) off += A[ p * K + q ] * A[ p * K + q ];
            if ( off < 1e-30 ) break;
            for ( int p = 0; p < K; ++p ) for ( int q = p + 1; q < K; ++q ) {
                const double apq = A[ p * K + q ];
                if ( std::fabs( apq ) < 1e-300 ) continue;
                const double th = ( A[ q * K + q ] - A[ p * K + p ] ) / ( 2 * apq ), t = ( th >= 0 ? 1 : -1 ) / ( std::fabs( th ) + std::sqrt( th * th + 1 ) );
                const double c = 1 / std::sqrt( t * t + 1 ), s = t * c;
                for ( int k = 0; k < K; ++k ) { const double akp = A[ k * K + p ], akq = A[ k * K + q ]; A[ k * K + p ] = c * akp - s * akq; A[ k * K + q ] = s * akp + c * akq; }
                for ( int k = 0; k < K; ++k ) { const double apk = A[ p * K + k ], aqk = A[ q * K + k ]; A[ p * K + k ] = c * apk - s * aqk; A[ q * K + k ] = s * apk + c * aqk; }
                for ( int k = 0; k < K; ++k ) { const double ukp = U[ k * K + p ], ukq = U[ k * K + q ]; U[ k * K + p ] = c * ukp - s * ukq; U[ k * K + q ] = s * ukp + c * ukq; }
            }
        }
        double lmax = 0; for ( int p = 0; p < K; ++p ) lmax = std::max( lmax, A[ p * K + p ] );
        std::vector<int> keep; for ( int p = 0; p < K; ++p ) if ( A[ p * K + p ] > 1e-12 * lmax ) keep.push_back( p );
        const int mk = int( keep.size() );
        std::vector<double> Wm( size_t( K ) * mk );
        for ( int q = 0; q < mk; ++q ) for ( int p = 0; p < K; ++p ) Wm[ size_t( p ) * mk + q ] = U[ p * K + keep[ q ] ] / std::sqrt( A[ keep[ q ] * K + keep[ q ] ] );
        std::fill( P.begin(), P.begin() + SI( mk ) * n, 0.0 ); std::fill( HP.begin(), HP.begin() + SI( mk ) * n, 0.0 );
        combine( P.data(), Z.data(), K, Wm, mk, 1 ); combine( HP.data(), HZ.data(), K, Wm, mk, 1 );
        m = mk;
        std::vector<double> al;
        gram( P.data(), m, r.data(), 1, al );
        par.slices( NB, n * ( 2 * m + 4 ), [&]( int c0, int c1, int ) {
            auto [ i0, i1 ] = rows( c0, c1 );
            for ( int p = 0; p < m; ++p ) {
                const double a = al[ p ], *pv = P.data() + SI( p ) * n, *hv = HP.data() + SI( p ) * n;
                #pragma omp simd
                for ( SI i = i0; i < i1; ++i ) { x[ i ] += a * pv[ i ]; r[ i ] -= a * hv[ i ]; }
            }
        } );
        // the true residual ( one product H x ): the recurrence drifts at tight tolerances
        matvecs( x.data(), r.data(), 1 );
        par.slices( NB, n * 3, [&]( int c0, int c1, int ) { auto [ i0, i1 ] = rows( c0, c1 ); for ( SI i = i0; i < i1; ++i ) r[ i ] = b[ i ] - r[ i ]; } );
        if ( norm( r.data() ) < rtol * nb ) { ++it; break; }
        if ( it >= 300 ) break;
    }
    return it;
}

// ------------------------------------------------------------------------------------------------ boxmg: structured multigrid
// Black-box multigrid on the grid ( Dendy 1982 ): coarsening by 2 in both directions, fixed ( coarse ( A, B ) = fine ( 2A, 2B ),
// ( n + 1 ) / 2 points per direction: any size ), interpolation from the operator ( the stencil collapsed across the direction
// of interpolation on the edges, the 9-point equation on the cell centres ), Galerkin coarse operators stencil by stencil ( 9
// points, no graph, no hashing ), symmetric 4-colour Gauss-Seidel, a dense solve at the bottom; V( 1, 1 ) as the preconditioner
// of a CG on the exact operator. The couplings beyond the 9-point stencil are lumped on a path of 9-point links for the
// hierarchy ( zero row sums kept ).
struct BoxMG {
    struct Level {
        int na = 0, nb = 0;
        SI n = 0;
        std::vector<double> S;                           // S[ k * n + i ], k = ( da + 1 ) * 3 + ( db + 1 ), the matrix entries ( centre k = 4 )
        std::vector<int> pc;                             // P to the next level: 4 slots per fine point ( coarse index or -1 )
        std::vector<double> pw;
        std::vector<double> x, b, r;                     // work vectors of the cycle
        std::vector<double> rcp, rid, ccp, cid;          // the Thomas factors of the row lines ( along b ) and of the column lines ( along a )
        std::vector<double> scratch;                     // per thread, a line
    };
    std::vector<Level> lv;
    std::vector<double> chol;                            // the bottom, dense Cholesky of A + alpha 1 1^T / n
    int nc = 0;
    grid::Par par;
    int nu = 1;
    int smoother = 1;                                    // 0: 4-colour Gauss-Seidel, 1: alternating zebra lines

    static int kof( int da, int db ) { return ( da + 1 ) * 3 + ( db + 1 ); }

    /// the 9-point stencil of the fine level, the couplings beyond lumped on paths of 9-point links ( zero row sums kept )
    static void level0( const Laplacian &L, int &na, int &nb, std::vector<double> &Sv ) {
        const int N = int( std::lround( std::sqrt( double( L.n ) ) ) );
        na = nb = N; Sv.assign( 9 * L.n, 0 );
        double *S = Sv.data();
        const SI n = L.n;
        for ( SI i = 0; i < n; ++i ) S[ 4 * n + i ] = L.dia[ i ];
        for ( SI i = 0; i < n; ++i ) {
            const int a = int( i / N ), b = int( i % N );
            for ( SI e = L.row[ i ]; e < L.row[ i + 1 ]; ++e ) {
                const SI j = L.col[ e ];
                const int da = int( j / N ) - a, db = int( j % N ) - b;
                const double w = L.c[ e ];
                if ( std::abs( da ) <= 1 && std::abs( db ) <= 1 ) { S[ kof( da, db ) * n + i ] -= w; continue; }
                if ( j < i ) continue;
                S[ 4 * n + i ] -= w; S[ 4 * n + j ] -= w;
                const int steps = std::max( std::abs( da ), std::abs( db ) );
                int pa = a, pb = b, ra = da, rb = db;
                for ( int s = 0; s < steps; ++s ) {
                    const int sa = ( ra > 0 ) - ( ra < 0 ), sb = ( rb > 0 ) - ( rb < 0 );
                    const SI p = SI( pa ) * N + pb, q = SI( pa + sa ) * N + pb + sb;
                    const double wl = w * steps;
                    S[ 4 * n + p ] += wl; S[ 4 * n + q ] += wl;
                    S[ kof( sa, sb ) * n + p ] -= wl; S[ kof( -sa, -sb ) * n + q ] -= wl;
                    pa += sa; pb += sb; ra -= sa; rb -= sb;
                }
            }
        }
    }

    void build( const Laplacian &L, const grid::Par &par_ ) {
        const double tb0 = now_s();
        par = par_;
        lv.clear();
        const int N = int( std::lround( std::sqrt( double( L.n ) ) ) );
        Level l0; l0.na = N; l0.nb = N; l0.n = L.n; l0.S.assign( 9 * l0.n, 0 );
        double *S = l0.S.data();
        const SI n = l0.n;
        for ( SI i = 0; i < n; ++i ) S[ 4 * n + i ] = L.dia[ i ];
        for ( SI i = 0; i < n; ++i ) {
            const int a = int( i / N ), b = int( i % N );
            for ( SI e = L.row[ i ]; e < L.row[ i + 1 ]; ++e ) {
                const SI j = L.col[ e ];
                const int da = int( j / N ) - a, db = int( j % N ) - b;
                const double w = L.c[ e ];
                if ( std::abs( da ) <= 1 && std::abs( db ) <= 1 ) { S[ kof( da, db ) * n + i ] -= w; continue; }
                if ( j < i ) continue;                    // ( a far pair once: lumped on a path of 9-point links from i to j )
                S[ 4 * n + i ] -= w; S[ 4 * n + j ] -= w;
                const int steps = std::max( std::abs( da ), std::abs( db ) );
                int pa = a, pb = b, ra = da, rb = db;
                for ( int s = 0; s < steps; ++s ) {
                    const int sa = ( ra > 0 ) - ( ra < 0 ), sb = ( rb > 0 ) - ( rb < 0 );
                    const SI p = SI( pa ) * N + pb, q = SI( pa + sa ) * N + pb + sb;
                    const double wl = w * steps;
                    S[ 4 * n + p ] += wl; S[ 4 * n + q ] += wl;
                    S[ kof( sa, sb ) * n + p ] -= wl; S[ kof( -sa, -sb ) * n + q ] -= wl;
                    pa += sa; pb += sb; ra -= sa; rb -= sb;
                }
            }
        }
        lv.push_back( std::move( l0 ) );
        const double tp0 = now_s();
        while ( lv.back().n > 64 && std::min( lv.back().na, lv.back().nb ) > 2 ) coarsen();
        const double tp1 = now_s();
        bottom();
        const double tp2 = now_s();
        for ( auto &l : lv ) { l.x.assign( l.n, 0 ); l.b.assign( l.n, 0 ); l.r.assign( l.n, 0 ); factor( l ); }
        if ( std::getenv( "BOXMG_PROF" ) ) std::fprintf( stderr, "setup: level 0 %.2f ms, coarsen %.2f, bottom %.2f, factors %.2f\n", ( tp0 - tb0 ) * 1e3, ( tp1 - tp0 ) * 1e3, ( tp2 - tp1 ) * 1e3, ( now_s() - tp2 ) * 1e3 );
    }

    void coarsen() {
        Level &f = lv.back();
        const int na = f.na, nb = f.nb, ma = ( na + 1 ) / 2, mb = ( nb + 1 ) / 2;
        const SI n = f.n, m = SI( ma ) * mb;
        f.pc.assign( 4 * n, -1 ); f.pw.assign( 4 * n, 0 );
        const double *S = f.S.data();
        auto s = [&]( int k, int a, int b ) { return S[ k * n + SI( a ) * nb + b ]; };
        // edges and coarse points first ( the centres read the edges' weights )
        auto set = [&]( SI i, int slot, int A, int B, double w ) { f.pc[ 4 * i + slot ] = A * mb + B; f.pw[ 4 * i + slot ] = w; };
        par.slices( na, n * 20, [&]( int a0, int a1, int ) {
            for ( int a = a0; a < a1; ++a ) for ( int b = 0; b < nb; ++b ) {
                const SI i = SI( a ) * nb + b;
                if ( a % 2 == 0 && b % 2 == 0 ) set( i, 0, a / 2, b / 2, 1.0 );
                else if ( a % 2 == 1 && b % 2 == 0 ) {      // between ( a - 1 ) / 2 and ( a + 1 ) / 2 along a: collapse along b
                    const double aw = s( 0, a, b ) + s( 1, a, b ) + s( 2, a, b ), ae = s( 6, a, b ) + s( 7, a, b ) + s( 8, a, b ), ac = s( 3, a, b ) + s( 4, a, b ) + s( 5, a, b );
                    set( i, 0, ( a - 1 ) / 2, b / 2, -aw / ac );
                    if ( a + 1 < na ) set( i, 1, ( a + 1 ) / 2, b / 2, -ae / ac );
                } else if ( a % 2 == 0 && b % 2 == 1 ) {
                    const double an = s( 0, a, b ) + s( 3, a, b ) + s( 6, a, b ), as = s( 2, a, b ) + s( 5, a, b ) + s( 8, a, b ), ac = s( 1, a, b ) + s( 4, a, b ) + s( 7, a, b );
                    set( i, 0, a / 2, ( b - 1 ) / 2, -an / ac );
                    if ( b + 1 < nb ) set( i, 1, a / 2, ( b + 1 ) / 2, -as / ac );
                }
            }
        } );
        auto wto = [&]( int a, int b, int A, int B ) {    // the weight of coarse ( A, B ) in P of fine ( a, b ), from the parities ( fixed slots )
            if ( a < 0 || b < 0 || a >= na || b >= nb ) return 0.0;
            const SI i = SI( a ) * nb + b;
            const int sa = 2 * A - a, sb = 2 * B - b;
            if ( sa < -1 || sa > 1 || sb < -1 || sb > 1 ) return 0.0;
            const bool oa = a & 1, ob = b & 1;
            if ( ! oa && ! ob ) return sa == 0 && sb == 0 ? 1.0 : 0.0;
            if ( oa && ! ob ) return sb != 0 || sa == 0 ? 0.0 : f.pw[ 4 * i + ( sa > 0 ) ];
            if ( ! oa && ob ) return sa != 0 || sb == 0 ? 0.0 : f.pw[ 4 * i + ( sb > 0 ) ];
            return sa == 0 || sb == 0 ? 0.0 : f.pw[ 4 * i + ( sa > 0 ) * 2 + ( sb > 0 ) ];
        };
        par.slices( na, n * 40, [&]( int a0, int a1, int ) {
            for ( int a = a0; a < a1; ++a ) if ( a % 2 == 1 ) for ( int b = 1; b < nb; b += 2 ) {
                const SI i = SI( a ) * nb + b;
                for ( int sa = -1; sa <= 1; sa += 2 ) for ( int sb = -1; sb <= 1; sb += 2 ) {
                    const int ca = a + sa, cb = b + sb;
                    if ( ca < 0 || cb < 0 || ca >= na || cb >= nb ) continue;
                    const int A = ca / 2, B = cb / 2;
                    const double w = -( s( kof( sa, sb ), a, b ) + s( kof( sa, 0 ), a, b ) * wto( a + sa, b, A, B ) + s( kof( 0, sb ), a, b ) * wto( a, b + sb, A, B ) ) / s( 4, a, b );
                    set( i, ( sa > 0 ) * 2 + ( sb > 0 ), A, B, w );     // ( fixed slots: the restriction reads them by position )
                }
            }
        } );
        // Galerkin, gathered by coarse point
        Level c; c.na = ma; c.nb = mb; c.n = m; c.S.assign( 9 * m, 0 );
        par.slices( ma, n * 300, [&]( int A0, int A1, int ) {
            for ( int A = A0; A < A1; ++A ) for ( int B = 0; B < mb; ++B ) {
                const SI C = SI( A ) * mb + B;
                double acc[ 9 ] = { 0 };
                for ( int a = 2 * A - 1; a <= 2 * A + 1; ++a ) for ( int b = 2 * B - 1; b <= 2 * B + 1; ++b ) {
                    const double wf = wto( a, b, A, B );
                    if ( wf == 0 ) continue;
                    const SI fi = SI( a ) * nb + b;
                    for ( int da = -1; da <= 1; ++da ) for ( int db = -1; db <= 1; ++db ) {
                        const int ga = a + da, gb = b + db;
                        if ( ga < 0 || gb < 0 || ga >= na || gb >= nb ) continue;
                        const double sv = S[ kof( da, db ) * n + fi ];
                        if ( sv == 0 ) continue;
                        const SI gi = SI( ga ) * nb + gb;
                        for ( int q = 0; q < 4; ++q ) {
                            const int cg = f.pc[ 4 * gi + q ];
                            if ( cg < 0 ) continue;
                            const int dA = cg / mb - A, dB = cg % mb - B;
                            acc[ kof( dA, dB ) ] += wf * sv * f.pw[ 4 * gi + q ];
                        }
                    }
                }
                for ( int k = 0; k < 9; ++k ) c.S[ k * m + C ] = acc[ k ];
            }
        } );
        lv.push_back( std::move( c ) );
    }

    void bottom() {
        const Level &l = lv.back();
        nc = int( l.n );
        chol.assign( size_t( nc ) * nc, 0 );
        double md = 0;
        for ( int i = 0; i < nc; ++i ) md += l.S[ 4 * l.n + i ];
        md /= nc;
        for ( int i = 0; i < nc; ++i ) {
            const int a = i / l.nb, b = i % l.nb;
            for ( int da = -1; da <= 1; ++da ) for ( int db = -1; db <= 1; ++db ) {
                const int ga = a + da, gb = b + db;
                if ( ga < 0 || gb < 0 || ga >= l.na || gb >= l.nb ) continue;
                chol[ size_t( i ) * nc + ga * l.nb + gb ] += l.S[ kof( da, db ) * l.n + i ];
            }
            for ( int j = 0; j < nc; ++j ) chol[ size_t( i ) * nc + j ] += md / nc;
        }
        for ( int j = 0; j < nc; ++j ) {                 // Cholesky in place ( lower )
            double d = chol[ size_t( j ) * nc + j ];
            for ( int k = 0; k < j; ++k ) d -= chol[ size_t( j ) * nc + k ] * chol[ size_t( j ) * nc + k ];
            d = std::sqrt( std::max( d, 1e-300 ) );
            chol[ size_t( j ) * nc + j ] = d;
            for ( int i = j + 1; i < nc; ++i ) {
                double v = chol[ size_t( i ) * nc + j ];
                for ( int k = 0; k < j; ++k ) v -= chol[ size_t( i ) * nc + k ] * chol[ size_t( j ) * nc + k ];
                chol[ size_t( i ) * nc + j ] = v / d;
            }
        }
    }

    // 4-colour Gauss-Seidel sweep, the colours in `order`
    void gs( Level &l, const int *order ) const {
        const SI n = l.n;
        const double *S = l.S.data(), *b = l.b.data();
        double *x = l.x.data();
        for ( int ci = 0; ci < 4; ++ci ) {
            const int col = order[ ci ], ca = col / 2, cb = col % 2;
            par.slices( ( l.na - ca + 1 ) / 2, n * 5, [&]( int r0, int r1, int ) {
                for ( int rr = r0; rr < r1; ++rr ) {
                    const int a = ca + 2 * rr;
                    for ( int bb = cb; bb < l.nb; bb += 2 ) {
                        const SI i = SI( a ) * l.nb + bb;
                        double s = b[ i ];
                        for ( int da = -1; da <= 1; ++da ) {
                            const int ga = a + da;
                            if ( ga < 0 || ga >= l.na ) continue;
                            for ( int db = -1; db <= 1; ++db ) {
                                if ( ! da && ! db ) continue;
                                const int gb = bb + db;
                                if ( gb < 0 || gb >= l.nb ) continue;
                                s -= S[ kof( da, db ) * n + i ] * x[ SI( ga ) * l.nb + gb ];
                            }
                        }
                        x[ i ] = s / S[ 4 * n + i ];
                    }
                }
            } );
        }
    }
    void factor( Level &l ) const {
        const SI n = l.n;
        const double *S = l.S.data();
        l.rcp.assign( n, 0 ); l.rid.assign( n, 0 ); l.ccp.assign( n, 0 ); l.cid.assign( n, 0 );
        l.scratch.assign( size_t( std::max( par.nt, 1 ) ) * std::max( l.na, l.nb ), 0 );
        par.slices( l.na, n * 6, [&]( int a0, int a1, int ) {
            for ( int a = a0; a < a1; ++a ) {
                double cp = 0;
                for ( int b = 0; b < l.nb; ++b ) {
                    const SI i = SI( a ) * l.nb + b;
                    const double lo = b ? S[ 3 * n + i ] : 0, up = b + 1 < l.nb ? S[ 5 * n + i ] : 0;
                    const double id = 1 / ( S[ 4 * n + i ] - lo * cp );
                    cp = up * id; l.rcp[ i ] = cp; l.rid[ i ] = id;
                }
            }
        } );
        par.slices( l.nb, n * 6, [&]( int b0, int b1, int ) { for ( int b = b0; b < b1; ++b ) {
            double cp = 0;
            for ( int a = 0; a < l.na; ++a ) {
                const SI i = SI( a ) * l.nb + b;
                const double lo = a ? S[ 1 * n + i ] : 0, up = a + 1 < l.na ? S[ 7 * n + i ] : 0;
                const double id = 1 / ( S[ 4 * n + i ] - lo * cp );
                cp = up * id; l.ccp[ i ] = cp; l.cid[ i ] = id;
            }
        } } );
    }
    // the row lines of one parity ( along b, contiguous ): rhs with the rows a +- 1, then the factored Thomas
    void rows_fast( Level &l, int parity ) const {
        const SI n = l.n;
        const int nb = l.nb;
        const double *S = l.S.data(), *bv = l.b.data();
        double *x = l.x.data();
        par.slices( ( l.na - parity + 1 ) / 2, n * 6, [&]( int r0, int r1, int t ) {
            double *y = &l.scratch[ size_t( t ) * std::max( l.na, l.nb ) ];
            for ( int rr = r0; rr < r1; ++rr ) {
                const int a = parity + 2 * rr;
                const SI r0i = SI( a ) * nb;
                for ( int b = 0; b < nb; ++b ) y[ b ] = bv[ r0i + b ];
                for ( int da = -1; da <= 1; da += 2 ) {
                    const int ga = a + da;
                    if ( ga < 0 || ga >= l.na ) continue;
                    const double *xr = x + SI( ga ) * nb;
                    const double *sm = S + kof( da, -1 ) * n + r0i, *s0 = S + kof( da, 0 ) * n + r0i, *sp = S + kof( da, 1 ) * n + r0i;
                    y[ 0 ] -= s0[ 0 ] * xr[ 0 ] + ( nb > 1 ? sp[ 0 ] * xr[ 1 ] : 0 );
                    #pragma omp simd
                    for ( int b = 1; b < nb - 1; ++b ) y[ b ] -= sm[ b ] * xr[ b - 1 ] + s0[ b ] * xr[ b ] + sp[ b ] * xr[ b + 1 ];
                    if ( nb > 1 ) y[ nb - 1 ] -= sm[ nb - 1 ] * xr[ nb - 2 ] + s0[ nb - 1 ] * xr[ nb - 1 ];
                }
                const double *lo = S + 3 * n + r0i, *cp = l.rcp.data() + r0i, *id = l.rid.data() + r0i;
                double prev = 0;
                for ( int b = 0; b < nb; ++b ) { prev = ( y[ b ] - ( b ? lo[ b ] * prev : 0 ) ) * id[ b ]; y[ b ] = prev; }
                double nx = 0;
                double *xr = x + r0i;
                for ( int b = nb - 1; b >= 0; --b ) { nx = y[ b ] - cp[ b ] * nx; xr[ b ] = nx; }
            }
        } );
    }
    // the column lines of one parity ( along a ): the recursion over a, all the columns of a slice of b at once
    void cols_fast( Level &l, int parity ) const {
        const SI n = l.n;
        const int nb = l.nb, na = l.na;
        const double *S = l.S.data(), *bv = l.b.data();
        double *x = l.x.data();
        par.slices( nb, n * 6, [&]( int b0, int b1, int ) {
            const int bs = b0 + ( ( b0 % 2 ) != parity );
            for ( int a = 0; a < na; ++a ) {
                const SI ri = SI( a ) * nb;
                for ( int b = bs; b < b1; b += 2 ) {
                    const SI i = ri + b;
                    double rhs = bv[ i ];
                    for ( int db = -1; db <= 1; db += 2 ) {
                        const int gb = b + db;
                        if ( gb < 0 || gb >= nb ) continue;
                        if ( a ) rhs -= S[ kof( -1, db ) * n + i ] * x[ i - nb + db ];
                        rhs -= S[ kof( 0, db ) * n + i ] * x[ i + db ];
                        if ( a + 1 < na ) rhs -= S[ kof( 1, db ) * n + i ] * x[ i + nb + db ];
                    }
                    x[ i ] = ( rhs - ( a ? S[ 1 * n + i ] * x[ i - nb ] : 0 ) ) * l.cid[ i ];
                }
            }
            for ( int a = na - 2; a >= 0; --a ) {
                const SI ri = SI( a ) * nb;
                for ( int b = bs; b < b1; b += 2 ) x[ ri + b ] -= l.ccp[ ri + b ] * x[ ri + nb + b ];
            }
        } );
    }
    // zebra line Gauss-Seidel: the lines of one parity solved exactly ( Thomas ), the 9-point couplings to the other lines
    // on the right-hand side. dir 0: lines along b ( a fixed ), dir 1: lines along a ( b fixed )
    void lines( Level &l, int dir, int parity ) const {
        const SI n = l.n;
        const double *S = l.S.data(), *b = l.b.data();
        double *x = l.x.data();
        const int nl = dir == 0 ? l.na : l.nb, len = dir == 0 ? l.nb : l.na;
        auto idx = [&]( int line, int pos ) { return dir == 0 ? SI( line ) * l.nb + pos : SI( pos ) * l.nb + line; };
        const int klo = dir == 0 ? kof( 0, -1 ) : kof( -1, 0 ), khi = dir == 0 ? kof( 0, 1 ) : kof( 1, 0 );
        par.slices( ( nl - parity + 1 ) / 2, n * 8, [&]( int r0, int r1, int ) {
            std::vector<double> cp( len ), dp( len );
            for ( int rr = r0; rr < r1; ++rr ) {
                const int line = parity + 2 * rr;
                for ( int pos = 0; pos < len; ++pos ) {
                    const SI i = idx( line, pos );
                    double rhs = b[ i ];
                    for ( int o = -1; o <= 1; o += 2 ) {          // the neighbouring lines
                        const int ol = line + o;
                        if ( ol < 0 || ol >= nl ) continue;
                        for ( int dp_ = -1; dp_ <= 1; ++dp_ ) {
                            const int op = pos + dp_;
                            if ( op < 0 || op >= len ) continue;
                            const int k = dir == 0 ? kof( o, dp_ ) : kof( dp_, o );
                            rhs -= S[ k * n + i ] * x[ idx( ol, op ) ];
                        }
                    }
                    const double lo = pos ? S[ klo * n + i ] : 0, up = pos + 1 < len ? S[ khi * n + i ] : 0;
                    const double den = S[ 4 * n + i ] - ( pos ? lo * cp[ pos - 1 ] : 0 );
                    cp[ pos ] = up / den;
                    dp[ pos ] = ( rhs - ( pos ? lo * dp[ pos - 1 ] : 0 ) ) / den;
                }
                double nx = 0;
                for ( int pos = len - 1; pos >= 0; --pos ) { nx = dp[ pos ] - ( pos + 1 < len ? cp[ pos ] * nx : 0 ); x[ idx( line, pos ) ] = nx; }
            }
        } );
    }
    void smooth( Level &l, bool pre ) const {
        if ( smoother == 0 ) { static const int fwd[ 4 ] = { 0, 1, 2, 3 }, bwd[ 4 ] = { 3, 2, 1, 0 }; gs( l, pre ? fwd : bwd ); return; }
        if ( smoother == 2 ) {
            if ( pre ) { lines( l, 0, 0 ); lines( l, 0, 1 ); lines( l, 1, 0 ); lines( l, 1, 1 ); }
            else { lines( l, 1, 1 ); lines( l, 1, 0 ); lines( l, 0, 1 ); lines( l, 0, 0 ); }
            return;
        }
        if ( pre ) { rows_fast( l, 0 ); rows_fast( l, 1 ); cols_fast( l, 0 ); cols_fast( l, 1 ); }
        else { cols_fast( l, 1 ); cols_fast( l, 0 ); rows_fast( l, 1 ); rows_fast( l, 0 ); }
    }
    void residual( Level &l ) const {
        const SI n = l.n;
        if ( smoother == 1 ) {
            const int nb = l.nb;
            const double *S = l.S.data(), *x = l.x.data(), *bv = l.b.data();
            double *r = l.r.data();
            par.slices( l.na, n * 11, [&]( int a0, int a1, int ) {
                for ( int a = a0; a < a1; ++a ) {
                    const SI r0i = SI( a ) * nb;
                    for ( int b = 0; b < nb; ++b ) r[ r0i + b ] = bv[ r0i + b ];
                    for ( int da = -1; da <= 1; ++da ) {
                        const int ga = a + da;
                        if ( ga < 0 || ga >= l.na ) continue;
                        const double *xr = x + SI( ga ) * nb;
                        const double *sm = S + kof( da, -1 ) * n + r0i, *s0 = S + kof( da, 0 ) * n + r0i, *sp = S + kof( da, 1 ) * n + r0i;
                        double *rr = r + r0i;
                        rr[ 0 ] -= s0[ 0 ] * xr[ 0 ] + ( nb > 1 ? sp[ 0 ] * xr[ 1 ] : 0 );
                        #pragma omp simd
                        for ( int b = 1; b < nb - 1; ++b ) rr[ b ] -= sm[ b ] * xr[ b - 1 ] + s0[ b ] * xr[ b ] + sp[ b ] * xr[ b + 1 ];
                        if ( nb > 1 ) rr[ nb - 1 ] -= sm[ nb - 1 ] * xr[ nb - 2 ] + s0[ nb - 1 ] * xr[ nb - 1 ];
                    }
                }
            } );
            return;
        }
        const double *S = l.S.data(), *x = l.x.data(), *b = l.b.data();
        double *r = l.r.data();
        par.slices( l.na, n * 11, [&]( int a0, int a1, int ) {
            for ( int a = a0; a < a1; ++a ) for ( int bb = 0; bb < l.nb; ++bb ) {
                const SI i = SI( a ) * l.nb + bb;
                double s = b[ i ];
                for ( int da = -1; da <= 1; ++da ) {
                    const int ga = a + da;
                    if ( ga < 0 || ga >= l.na ) continue;
                    for ( int db = -1; db <= 1; ++db ) {
                        const int gb = bb + db;
                        if ( gb < 0 || gb >= l.nb ) continue;
                        s -= S[ kof( da, db ) * n + i ] * x[ SI( ga ) * l.nb + gb ];
                    }
                }
                r[ i ] = s;
            }
        } );
    }
    void cycle( int k ) {
        Level &l = lv[ k ];
        if ( k + 1 == int( lv.size() ) ) {                // the bottom: forward / backward substitution
            std::vector<double> y( l.b );
            double mb = 0; for ( double v : y ) mb += v; mb /= nc; for ( double &v : y ) v -= mb;
            for ( int i = 0; i < nc; ++i ) { double v = y[ i ]; for ( int j = 0; j < i; ++j ) v -= chol[ size_t( i ) * nc + j ] * y[ j ]; y[ i ] = v / chol[ size_t( i ) * nc + i ]; }
            for ( int i = nc - 1; i >= 0; --i ) { double v = y[ i ]; for ( int j = i + 1; j < nc; ++j ) v -= chol[ size_t( j ) * nc + i ] * y[ j ]; y[ i ] = v / chol[ size_t( i ) * nc + i ]; }
            l.x = y;
            return;
        }
        std::fill( l.x.begin(), l.x.end(), 0.0 );
        for ( int s = 0; s < nu; ++s ) smooth( l, true );
        residual( l );
        Level &c = lv[ k + 1 ];
        const int mb = c.nb;
        if ( smoother == 1 ) par.slices( c.na, l.n * 9, [&]( int A0, int A1, int ) {   // restriction, by the fixed slots
            const int na = l.na, nb = l.nb;
            const double *r = l.r.data(), *w = l.pw.data();
            auto at = [&]( int a, int b ) { return SI( a ) * nb + b; };
            for ( int A = A0; A < A1; ++A ) for ( int B = 0; B < mb; ++B ) {
                const int a = 2 * A, b = 2 * B;
                double s = r[ at( a, b ) ];
                if ( a > 0 ) s += w[ 4 * at( a - 1, b ) + 1 ] * r[ at( a - 1, b ) ];
                if ( a + 1 < na ) s += w[ 4 * at( a + 1, b ) + 0 ] * r[ at( a + 1, b ) ];
                if ( b > 0 ) s += w[ 4 * at( a, b - 1 ) + 1 ] * r[ at( a, b - 1 ) ];
                if ( b + 1 < nb ) s += w[ 4 * at( a, b + 1 ) + 0 ] * r[ at( a, b + 1 ) ];
                if ( a > 0 && b > 0 ) s += w[ 4 * at( a - 1, b - 1 ) + 3 ] * r[ at( a - 1, b - 1 ) ];
                if ( a > 0 && b + 1 < nb ) s += w[ 4 * at( a - 1, b + 1 ) + 2 ] * r[ at( a - 1, b + 1 ) ];
                if ( a + 1 < na && b > 0 ) s += w[ 4 * at( a + 1, b - 1 ) + 1 ] * r[ at( a + 1, b - 1 ) ];
                if ( a + 1 < na && b + 1 < nb ) s += w[ 4 * at( a + 1, b + 1 ) + 0 ] * r[ at( a + 1, b + 1 ) ];
                c.b[ SI( A ) * mb + B ] = s;
            }
        } ); else
        par.slices( c.na, l.n * 9, [&]( int A0, int A1, int ) {        // restriction, gathered
            for ( int A = A0; A < A1; ++A ) for ( int B = 0; B < mb; ++B ) {
                const int C = A * mb + B;
                double s = 0;
                for ( int a = std::max( 2 * A - 1, 0 ); a <= std::min( 2 * A + 1, l.na - 1 ); ++a )
                    for ( int b = std::max( 2 * B - 1, 0 ); b <= std::min( 2 * B + 1, l.nb - 1 ); ++b ) {
                        const SI i = SI( a ) * l.nb + b;
                        for ( int q = 0; q < 4; ++q ) if ( l.pc[ 4 * i + q ] == C ) s += l.pw[ 4 * i + q ] * l.r[ i ];
                    }
                c.b[ C ] = s;
            }
        } );
        cycle( k + 1 );
        par.slices( l.na, l.n * 9, [&]( int a0, int a1, int ) {          // prolongation
            for ( SI i = SI( a0 ) * l.nb; i < SI( a1 ) * l.nb; ++i )
                for ( int q = 0; q < 4; ++q ) { const int cc = l.pc[ 4 * i + q ]; if ( cc >= 0 ) l.x[ i ] += l.pw[ 4 * i + q ] * c.x[ cc ]; }
        } );
        for ( int s = 0; s < nu; ++s ) smooth( l, false );
    }
    void apply( const double *r, double *z ) {
        std::copy( r, r + lv[ 0 ].n, lv[ 0 ].b.begin() );
        cycle( 0 );
        std::copy( lv[ 0 ].x.begin(), lv[ 0 ].x.end(), z );
    }
};

static int pcg_boxmg( const Laplacian &L, BoxMG &M, const std::vector<double> &b0, std::vector<double> &x, double rtol, const grid::Par &par ) {
    const SI n = L.n;
    std::vector<double> b( b0 ), r( n ), z( n ), p( n ), q( n );
    double mb = 0; for ( SI i = 0; i < n; ++i ) mb += b[ i ]; mb /= double( n );
    for ( SI i = 0; i < n; ++i ) b[ i ] -= mb;
    x.assign( n, 0 ); r = b;
    const int NB = int( n / 2048 + 1 );
    auto dot = [&]( const std::vector<double> &u, const std::vector<double> &v ) {
        return par.template sum<double>( NB, n, [&]( int c0, int c1 ) { double s = 0; for ( SI i = SI( c0 ) * 2048; i < std::min( n, SI( c1 ) * 2048 ); ++i ) s += u[ i ] * v[ i ]; return s; } );
    };
    auto prec = [&]() { M.apply( r.data(), z.data() ); double s = 0; for ( SI i = 0; i < n; ++i ) s += z[ i ]; s /= double( n ); for ( SI i = 0; i < n; ++i ) z[ i ] -= s; };
    const double nb = std::sqrt( dot( b, b ) );
    prec(); p = z;
    double rz = dot( r, z );
    int it = 0;
    for ( ; it < 10000; ++it ) {
        par.slices( NB, n * 10, [&]( int c0, int c1, int ) {
            for ( SI i = SI( c0 ) * 2048; i < std::min( n, SI( c1 ) * 2048 ); ++i ) {
                double s = L.dia[ i ] * p[ i ];
                for ( SI e = L.row[ i ]; e < L.row[ i + 1 ]; ++e ) s -= L.c[ e ] * p[ L.col[ e ] ];
                q[ i ] = s;
            }
        } );
        const double al = rz / dot( p, q );
        par.slices( NB, n * 4, [&]( int c0, int c1, int ) { for ( SI i = SI( c0 ) * 2048; i < std::min( n, SI( c1 ) * 2048 ); ++i ) { x[ i ] += al * p[ i ]; r[ i ] -= al * q[ i ]; } } );
        if ( std::sqrt( dot( r, r ) ) < rtol * nb ) { ++it; break; }
        prec();
        const double rz2 = dot( r, z ), be = rz2 / rz;
        par.slices( NB, n * 3, [&]( int c0, int c1, int ) { for ( SI i = SI( c0 ) * 2048; i < std::min( n, SI( c1 ) * 2048 ); ++i ) p[ i ] = z[ i ] + be * p[ i ]; } );
        rz = rz2;
    }
    return it;
}

// ------------------------------------------------------------------------------------------------ tentbox: tents with BoxMG bases
// The library's tents ( additive over the semi-coarsened grids ( la, lb ), no smoothing, each grid scaled by the balance of its
// x / y energies ) with operator-dependent bases: each halving along one direction interpolates with BoxMG's 1D weights ( the
// stencil collapsed across: -a_W / a_C, -a_E / a_C ) instead of the fixed hats, each grid has its Galerkin 9-point operator and
// is scaled by balance( e_a, e_b ) / its diagonal. Any size: ( n + 1 ) / 2 at each halving.
struct TentBox {
    // every halving along `dir`: fine position p has two parents ( coarse positions pc[ 2 i ], pc[ 2 i + 1 ], -1 if none ) with weights
    // scheme 0 `v05`: vertex-centred ( coarse c = fine 2c ), fixed 1/2; 1 `vbox`: vertex-centred, BoxMG's collapsed weights;
    // 2 `c75`: cell-centred ( coarse c = fine 2c, 2c + 1 ), the tents' 3/4, 1/4; 3 `cres`: cell-centred, linear in the resistive
    // distance between the coarse centres ( the collapsed conductances of the links along dir )
    struct Grid {
        int na = 0, nb = 0, dir = -1;
        SI n = 0;
        std::vector<double> S, D, v;
        std::vector<int> pc;                             // 2 per point of the FINER grid
        std::vector<double> w;
    };
    std::vector<Grid> g;
    int La = 0, Lb = 0, scheme = 1;
    double pw = 0.5;
    grid::Par par;

    static int kof( int da, int db ) { return ( da + 1 ) * 3 + ( db + 1 ); }
    int gi( int la, int lb ) const { return la * ( Lb + 1 ) + lb; }

    void halve( const Grid &f, int dir, Grid &c ) const {
        const int na = f.na, nb = f.nb, len = dir == 0 ? na : nb, mlen = ( len + 1 ) / 2;
        const int ma = dir == 0 ? mlen : na, mb = dir == 1 ? mlen : nb;
        const SI n = f.n, m = SI( ma ) * mb;
        c.na = ma; c.nb = mb; c.n = m; c.dir = dir;
        c.pc.assign( 2 * n, -1 ); c.w.assign( 2 * n, 0 );
        const double *S = f.S.data();
        // collapsed conductance of the link p -> p + 1 along dir at point i ( > 0 )
        auto link = [&]( SI i ) { return dir == 0 ? -( S[ 6 * n + i ] + S[ 7 * n + i ] + S[ 8 * n + i ] ) : -( S[ 2 * n + i ] + S[ 5 * n + i ] + S[ 8 * n + i ] ); };
        const SI step = dir == 0 ? nb : 1;
        par.slices( na, n * 8, [&]( int a0, int a1, int ) {
            for ( int a = a0; a < a1; ++a ) for ( int b = 0; b < nb; ++b ) {
                const SI i = SI( a ) * nb + b;
                const int p = dir == 0 ? a : b;
                int *pc = &c.pc[ 2 * i ]; double *w = &c.w[ 2 * i ];
                if ( scheme <= 1 ) {
                    if ( p % 2 == 0 ) { pc[ 0 ] = p / 2; w[ 0 ] = 1; continue; }
                    pc[ 0 ] = ( p - 1 ) / 2; if ( p + 1 < len ) pc[ 1 ] = ( p + 1 ) / 2;
                    if ( scheme == 0 ) { w[ 0 ] = pc[ 1 ] >= 0 ? 0.5 : 1; w[ 1 ] = pc[ 1 ] >= 0 ? 0.5 : 0; continue; }
                    double lo, hi, ce;
                    if ( dir == 0 ) { lo = S[ 0 * n + i ] + S[ 1 * n + i ] + S[ 2 * n + i ]; hi = S[ 6 * n + i ] + S[ 7 * n + i ] + S[ 8 * n + i ]; ce = S[ 3 * n + i ] + S[ 4 * n + i ] + S[ 5 * n + i ]; }
                    else { lo = S[ 0 * n + i ] + S[ 3 * n + i ] + S[ 6 * n + i ]; hi = S[ 2 * n + i ] + S[ 5 * n + i ] + S[ 8 * n + i ]; ce = S[ 1 * n + i ] + S[ 4 * n + i ] + S[ 7 * n + i ]; }
                    w[ 0 ] = -lo / ce; if ( pc[ 1 ] >= 0 ) w[ 1 ] = -hi / ce;
                    continue;
                }
                // cell-centred: own coarse cell C = p / 2, the neighbour on the side of p ( left half: C - 1, right half: C + 1 )
                const int C = p / 2, side = p % 2 == 0 ? -1 : 1, Cn = C + side;
                pc[ 0 ] = C;
                const bool has = Cn >= 0 && Cn < mlen && ( side < 0 || 2 * Cn < len );
                if ( ! has ) { w[ 0 ] = 1; continue; }
                pc[ 1 ] = Cn;
                if ( scheme == 2 ) { w[ 0 ] = 0.75; w[ 1 ] = 0.25; continue; }
                // resistive distances: from the centre of C ( mid-link 2C - 2C+1 ) to p, and from p to the centre of Cn
                auto res = [&]( int q ) {                 // resistance of the link q -> q + 1 ( q in [ 0, len - 2 ] ) at this line
                    const SI iq = i + SI( q - p ) * step; const double cl = link( iq ); return cl > 0 ? 1 / cl : 1e300; };
                double d1, d2;
                if ( side > 0 ) {                          // p = 2C + 1; Cn = C + 1: centre of Cn = mid of link 2C+2 - 2C+3 ( or the cell 2C+2 if alone )
                    d1 = 2 * C + 1 < len ? 0.5 * res( 2 * C ) : 0;
                    d2 = res( p ) + ( 2 * Cn + 1 < len ? 0.5 * res( 2 * Cn ) : 0 );
                } else {                                   // p = 2C; Cn = C - 1: centre of Cn = mid of link 2Cn - 2Cn+1
                    d1 = 2 * C + 1 < len ? 0.5 * res( 2 * C ) : 0;
                    d2 = res( p - 1 ) + 0.5 * res( 2 * Cn );
                }
                const double t = d1 + d2 > 0 && d1 + d2 < 1e299 ? d1 / ( d1 + d2 ) : 0.25;
                w[ 0 ] = 1 - t; w[ 1 ] = t;
            }
        } );
        // Galerkin, by scatter per fine row into thread-private stencils would be heavy: gathered by coarse point
        c.S.assign( 9 * m, 0 );
        const int span = scheme <= 1 ? 1 : 2;             // the fine positions that may have c as a parent: 2c - span .. 2c + 1 + ( span - 1 )
        par.slices( ma, n * 60, [&]( int A0, int A1, int ) {
            for ( int A = A0; A < A1; ++A ) for ( int B = 0; B < mb; ++B ) {
                double acc[ 9 ] = { 0 };
                const int cpos = dir == 0 ? A : B;
                for ( int fp = 2 * cpos - span; fp <= 2 * cpos + span; ++fp ) {
                    const int a = dir == 0 ? fp : A, b = dir == 1 ? fp : B;
                    if ( a < 0 || a >= na || b < 0 || b >= nb ) continue;
                    const SI fi = SI( a ) * nb + b;
                    const double wf = c.pc[ 2 * fi ] == cpos ? c.w[ 2 * fi ] : c.pc[ 2 * fi + 1 ] == cpos ? c.w[ 2 * fi + 1 ] : 0;
                    if ( wf == 0 ) continue;
                    for ( int da = -1; da <= 1; ++da ) for ( int db = -1; db <= 1; ++db ) {
                        const int ga = a + da, gb = b + db;
                        if ( ga < 0 || gb < 0 || ga >= na || gb >= nb ) continue;
                        const double sv = S[ kof( da, db ) * n + fi ];
                        if ( sv == 0 ) continue;
                        const SI gidx = SI( ga ) * nb + gb;
                        const int oth = dir == 0 ? db : da;
                        for ( int q = 0; q < 2; ++q ) {
                            const int cp = c.pc[ 2 * gidx + q ];
                            if ( cp < 0 ) continue;
                            const int d = std::clamp( cp - cpos, -1, 1 );   // ( cell-centred: the couplings at distance 2 lumped on distance 1 )
                            acc[ dir == 0 ? kof( d, oth ) : kof( oth, d ) ] += wf * sv * c.w[ 2 * gidx + q ];
                        }
                    }
                }
                for ( int k = 0; k < 9; ++k ) c.S[ k * m + SI( A ) * mb + B ] = acc[ k ];
            }
        } );
    }

    void build( const Laplacian &L, const grid::Par &par_ ) {
        par = par_;
        Grid g0;
        BoxMG::level0( L, g0.na, g0.nb, g0.S ); g0.n = L.n;
        La = 0; for ( int s = g0.na; s > 2; s = ( s + 1 ) / 2 ) ++La;
        Lb = 0; for ( int s = g0.nb; s > 2; s = ( s + 1 ) / 2 ) ++Lb;
        g.assign( ( La + 1 ) * ( Lb + 1 ), Grid{} );
        g[ 0 ] = std::move( g0 );
        for ( int la = 1; la <= La; ++la ) halve( g[ gi( la - 1, 0 ) ], 0, g[ gi( la, 0 ) ] );
        for ( int la = 0; la <= La; ++la ) for ( int lb = 1; lb <= Lb; ++lb ) halve( g[ gi( la, lb - 1 ) ], 1, g[ gi( la, lb ) ] );
        for ( size_t q = 0; q < g.size(); ++q ) {
            Grid &G = g[ q ];
            G.v.assign( G.n, 0 );
            if ( q == 0 ) continue;
            G.D.assign( G.n, 0 );
            const double *S = G.S.data();
            for ( SI i = 0; i < G.n; ++i ) {
                const double ea = -( S[ 0 * G.n + i ] + S[ 1 * G.n + i ] + S[ 2 * G.n + i ] + S[ 6 * G.n + i ] + S[ 7 * G.n + i ] + S[ 8 * G.n + i ] );
                const double eb = -( S[ 0 * G.n + i ] + S[ 2 * G.n + i ] + S[ 3 * G.n + i ] + S[ 5 * G.n + i ] + S[ 6 * G.n + i ] + S[ 8 * G.n + i ] );
                const double lo = std::min( ea, eb ), hi = std::max( ea, eb );
                const double bal = pw == 0 ? 1.0 : hi > 0 ? std::pow( std::max( lo, 0.0 ) / hi, pw ) : 0.0;
                G.D[ i ] = S[ 4 * G.n + i ] > 0 ? alpha * bal / S[ 4 * G.n + i ] : 0;
            }
        }
        if ( fine ) {                                     // the line smoothers of the fine level ( BoxMG's, on the lumped 9-point stencil )
            sm.par = par; sm.smoother = 1; sm.lv.clear();
            BoxMG::Level l0; l0.na = g[ 0 ].na; l0.nb = g[ 0 ].nb; l0.n = g[ 0 ].n; l0.S = g[ 0 ].S;
            l0.x.assign( l0.n, 0 ); l0.b.assign( l0.n, 0 ); l0.r.assign( l0.n, 0 );
            sm.factor( l0 );
            sm.lv.push_back( std::move( l0 ) );
            t1.assign( g[ 0 ].n, 0 ); t2.assign( g[ 0 ].n, 0 );
        }
        if ( dmode == 1 ) {                              // the tents' scaling: directional energies from the fine conductances, restricted
            std::vector<std::vector<double>> ka( g.size() ), kb( g.size() );
            ka[ 0 ].assign( L.n, 0 ); kb[ 0 ].assign( L.n, 0 );
            const int N = g[ 0 ].na;
            for ( SI i = 0; i < L.n; ++i ) for ( SI e = L.row[ i ]; e < L.row[ i + 1 ]; ++e ) {
                const SI j = L.col[ e ];
                ka[ 0 ][ i ] += L.c[ e ] * std::abs( int( j / N ) - int( i / N ) );
                kb[ 0 ][ i ] += L.c[ e ] * std::abs( int( j % N ) - int( i % N ) );
            }
            for ( int la = 0; la <= La; ++la ) for ( int lb = 0; lb <= Lb; ++lb ) {
                const int q = gi( la, lb );
                if ( q == 0 ) continue;
                const int from = lb ? gi( la, lb - 1 ) : gi( la - 1, 0 );
                ka[ q ].assign( g[ q ].n, 0 ); kb[ q ].assign( g[ q ].n, 0 );
                restrict_( g[ from ], g[ q ], ka[ from ].data(), ka[ q ].data() );
                restrict_( g[ from ], g[ q ], kb[ from ].data(), kb[ q ].data() );
                for ( SI i = 0; i < g[ q ].n; ++i ) {
                    const double ea = alpha * 2.0 / 3 * ka[ q ][ i ] / std::pow( 4.0, la ), eb = alpha * 2.0 / 3 * kb[ q ][ i ] / std::pow( 4.0, lb ), d = ea + eb;
                    const double lo = std::min( ea, eb ), hi = std::max( ea, eb );
                    const bool kept = band < 0 || std::abs( la - lb ) <= band || la == 0 || lb == 0;
                    g[ q ].D[ i ] = kept && d > 0 && hi > 0 ? std::pow( beta, la + lb ) * ( pw == 0 ? 1.0 : std::pow( lo / hi, pw ) ) / d : 0;
                }
            }
        }
    }
    int fine = 0;                                        // 0: Jacobi term; 1: additive line Jacobi ( mean of the row and column solves ); 2: line GS - tents - line GS
    BoxMG sm;
    std::vector<double> t1, t2;
    double alpha = 1, beta = 1, omega = 1;
    int band = -1;
    int dmode = 0;                                       // 0: balance / Galerkin diagonal, 1: the tents' energies

    // coarse = P^T fine along dir, gathered by coarse line ( the parents of a fine line are the same all along it )
    void restrict_( const Grid &f, const Grid &c, const double *fv, double *cv ) const {
        const int na = f.na, nb = f.nb, ma = c.na, mb = c.nb, span = scheme <= 1 ? 1 : 2;
        par.slices( ma, f.n * 3, [&]( int A0, int A1, int ) {
            for ( int A = A0; A < A1; ++A ) {
                double *o = cv + SI( A ) * mb;
                std::fill( o, o + mb, 0.0 );
                if ( c.dir == 0 ) {
                    for ( int p = 2 * A - span; p <= 2 * A + span; ++p ) {
                        if ( p < 0 || p >= na ) continue;
                        const SI i0 = SI( p ) * nb;
                        for ( int q = 0; q < 2; ++q ) {
                            if ( c.pc[ 2 * i0 + q ] != A ) continue;
                            const double *r = fv + i0; const double *w = c.w.data() + 2 * i0 + q;
                            for ( int b = 0; b < nb; ++b ) o[ b ] += w[ 2 * b ] * r[ b ];
                        }
                    }
                } else {
                    const double *r = fv + SI( A ) * nb; const int *pc = c.pc.data() + 2 * SI( A ) * nb; const double *w = c.w.data() + 2 * SI( A ) * nb;
                    for ( int b = 0; b < nb; ++b ) { o[ pc[ 2 * b ] ] += w[ 2 * b ] * r[ b ]; if ( pc[ 2 * b + 1 ] >= 0 ) o[ pc[ 2 * b + 1 ] ] += w[ 2 * b + 1 ] * r[ b ]; }
                }
            }
        } );
    }
    void prolong_add( const Grid &f, const Grid &c, const double *cv, double *fv ) const {
        const int na = f.na, nb = f.nb, mb = c.nb;
        par.slices( na, f.n * 3, [&]( int a0, int a1, int ) {
            for ( int a = a0; a < a1; ++a ) {
                double *o = fv + SI( a ) * nb;
                const SI i0 = SI( a ) * nb;
                const int *pc = c.pc.data() + 2 * i0; const double *w = c.w.data() + 2 * i0;
                if ( c.dir == 0 ) {
                    const double *v0 = cv + SI( pc[ 0 ] ) * mb, *v1 = pc[ 1 ] >= 0 ? cv + SI( pc[ 1 ] ) * mb : nullptr;
                    for ( int b = 0; b < nb; ++b ) o[ b ] += w[ 2 * b ] * v0[ b ] + ( v1 ? w[ 2 * b + 1 ] * v1[ b ] : 0 );
                } else {
                    const double *v = cv + SI( a ) * mb;
                    for ( int b = 0; b < nb; ++b ) o[ b ] += w[ 2 * b ] * v[ pc[ 2 * b ] ] + ( pc[ 2 * b + 1 ] >= 0 ? w[ 2 * b + 1 ] * v[ pc[ 2 * b + 1 ] ] : 0 );
                }
            }
        } );
    }

    void apply( const Laplacian &L, const double *r, double *z ) {
        if ( fine == 2 ) {                                // multiplicative: pre-smoothing, the tents on the residual, post-smoothing
            BoxMG::Level &l = sm.lv[ 0 ];
            const SI n = L.n;
            std::copy( r, r + n, l.b.begin() ); std::fill( l.x.begin(), l.x.end(), 0.0 );
            sm.smooth( l, true );
            sm.residual( l );
            fine = 0; apply( L, l.r.data(), t1.data() ); fine = 2;
            for ( SI i = 0; i < n; ++i ) l.x[ i ] += t1[ i ];
            sm.smooth( l, false );
            std::copy( l.x.begin(), l.x.end(), z );
            return;
        }
        const SI n = L.n;
        std::copy( r, r + n, g[ 0 ].v.begin() );
        for ( int la = 1; la <= La; ++la ) restrict_( g[ gi( la - 1, 0 ) ], g[ gi( la, 0 ) ], g[ gi( la - 1, 0 ) ].v.data(), g[ gi( la, 0 ) ].v.data() );
        for ( int la = 0; la <= La; ++la ) for ( int lb = 1; lb <= Lb; ++lb ) restrict_( g[ gi( la, lb - 1 ) ], g[ gi( la, lb ) ], g[ gi( la, lb - 1 ) ].v.data(), g[ gi( la, lb ) ].v.data() );
        for ( size_t q = 1; q < g.size(); ++q ) { Grid &G = g[ q ]; for ( SI i = 0; i < G.n; ++i ) G.v[ i ] *= G.D[ i ]; }
        std::fill( g[ 0 ].v.begin(), g[ 0 ].v.end(), 0.0 );
        for ( int la = 0; la <= La; ++la ) for ( int lb = Lb; lb >= 1; --lb ) prolong_add( g[ gi( la, lb - 1 ) ], g[ gi( la, lb ) ], g[ gi( la, lb ) ].v.data(), g[ gi( la, lb - 1 ) ].v.data() );
        for ( int la = La; la >= 1; --la ) prolong_add( g[ gi( la - 1, 0 ) ], g[ gi( la, 0 ) ], g[ gi( la, 0 ) ].v.data(), g[ gi( la - 1, 0 ) ].v.data() );
        if ( fine == 1 ) {                                // line Jacobi: every line solved with its neighbours at zero, rows and columns averaged
            BoxMG::Level &l = sm.lv[ 0 ];
            std::copy( r, r + n, l.b.begin() );
            for ( int dir = 0; dir < 2; ++dir ) for ( int par_ = 0; par_ < 2; ++par_ ) {
                std::fill( l.x.begin(), l.x.end(), 0.0 );
                if ( dir == 0 ) sm.rows_fast( l, par_ ); else sm.cols_fast( l, par_ );
                for ( SI i = 0; i < n; ++i ) {
                    const int a = int( i / l.nb ), b = int( i % l.nb );
                    if ( ( dir == 0 ? a : b ) % 2 == par_ ) ( dir == 0 ? t1 : t2 )[ i ] = l.x[ i ];
                }
            }
            for ( SI i = 0; i < n; ++i ) z[ i ] = omega * 0.5 * ( t1[ i ] + t2[ i ] ) + g[ 0 ].v[ i ];
            return;
        }
        for ( SI i = 0; i < n; ++i ) z[ i ] = omega * r[ i ] / L.dia[ i ] + g[ 0 ].v[ i ];
    }
};

template<class Prec>
static int pcg_prec( const Laplacian &L, Prec &&prec_apply, const std::vector<double> &b0, std::vector<double> &x, double rtol, const grid::Par &par ) {
    const SI n = L.n;
    std::vector<double> b( b0 ), r( n ), z( n ), p( n ), q( n );
    double mb = 0; for ( SI i = 0; i < n; ++i ) mb += b[ i ]; mb /= double( n );
    for ( SI i = 0; i < n; ++i ) b[ i ] -= mb;
    x.assign( n, 0 ); r = b;
    const int NB = int( n / 2048 + 1 );
    auto dot = [&]( const std::vector<double> &u, const std::vector<double> &v ) {
        return par.template sum<double>( NB, n, [&]( int c0, int c1 ) { double s = 0; for ( SI i = SI( c0 ) * 2048; i < std::min( n, SI( c1 ) * 2048 ); ++i ) s += u[ i ] * v[ i ]; return s; } );
    };
    auto prec = [&]() { prec_apply( r.data(), z.data() ); double s = 0; for ( SI i = 0; i < n; ++i ) s += z[ i ]; s /= double( n ); for ( SI i = 0; i < n; ++i ) z[ i ] -= s; };
    const double nb = std::sqrt( dot( b, b ) );
    prec(); p = z;
    double rz = dot( r, z );
    int it = 0;
    for ( ; it < 100000; ++it ) {
        par.slices( NB, n * 10, [&]( int c0, int c1, int ) {
            for ( SI i = SI( c0 ) * 2048; i < std::min( n, SI( c1 ) * 2048 ); ++i ) {
                double s = L.dia[ i ] * p[ i ];
                for ( SI e = L.row[ i ]; e < L.row[ i + 1 ]; ++e ) s -= L.c[ e ] * p[ L.col[ e ] ];
                q[ i ] = s;
            }
        } );
        const double al = rz / dot( p, q );
        par.slices( NB, n * 4, [&]( int c0, int c1, int ) { for ( SI i = SI( c0 ) * 2048; i < std::min( n, SI( c1 ) * 2048 ); ++i ) { x[ i ] += al * p[ i ]; r[ i ] -= al * q[ i ]; } } );
        if ( std::sqrt( dot( r, r ) ) < rtol * nb ) { ++it; break; }
        prec();
        const double rz2 = dot( r, z ), be = rz2 / rz;
        par.slices( NB, n * 3, [&]( int c0, int c1, int ) { for ( SI i = SI( c0 ) * 2048; i < std::min( n, SI( c1 ) * 2048 ); ++i ) p[ i ] = z[ i ] + be * p[ i ]; } );
        rz = rz2;
    }
    return it;
}

int main( int argc, char **argv ) {
    if ( argc < 5 ) { std::fprintf( stderr, "gridlin <tent|amg|jacobi|spread> <rtol> <reps> files...\n" ); return 1; }
    const std::string meth = argv[ 1 ];
    const double rtol = std::atof( argv[ 2 ] );
    const int reps = std::atoi( argv[ 3 ] );
    std::vector<Laplacian> Ls; std::vector<std::vector<double>> bs;
    for ( int i = 4; i < argc; ++i ) { Ls.emplace_back(); bs.emplace_back(); if ( ! load( argv[ i ], Ls.back(), bs.back() ) ) { std::printf( "JSON {\"error\": \"cannot load %s\"}\n", argv[ i ] ); return 1; } }
    if ( const char *e = std::getenv( "GRIDLIN_CROP" ) ) {     // keep the m x m corner of each system ( Neumann: the couplings out dropped )
        const int m = std::atoi( e );
        for ( size_t f = 0; f < Ls.size(); ++f ) {
            const Laplacian &L = Ls[ f ];
            const int N = int( std::lround( std::sqrt( double( L.n ) ) ) );
            Laplacian C; C.n = SI( m ) * m; C.row.assign( C.n + 1, 0 ); C.dia.assign( C.n, 0 );
            std::vector<double> bc( C.n );
            for ( int a = 0; a < m; ++a ) for ( int b = 0; b < m; ++b ) {
                const SI i = SI( a ) * N + b, ci = SI( a ) * m + b;
                for ( SI e2 = L.row[ i ]; e2 < L.row[ i + 1 ]; ++e2 ) {
                    const int ja = int( L.col[ e2 ] / N ), jb = int( L.col[ e2 ] % N );
                    if ( ja >= m || jb >= m ) continue;
                    C.col.push_back( SI( ja ) * m + jb ); C.c.push_back( L.c[ e2 ] ); C.dia[ ci ] += L.c[ e2 ];
                }
                C.row[ ci + 1 ] = SI( C.col.size() );
                bc[ ci ] = bs[ f ][ i ];
            }
            Ls[ f ] = std::move( C ); bs[ f ] = bc;
        }
    }
    const int nf = int( Ls.size() );
    static const CpuQueue queue;
    const grid::Par par( queue );
    double best = 1e300, best_setup = 0, worst = 0; long its = 0;
    for ( int rep = 0; rep < reps; ++rep ) {
        double t_setup = 0, w = 0; long it_sum = 0;
        double t_check = 0;
        const double t0 = now_s();
        if ( meth == "amg" ) {
            sdotplan::LinearOptions o; o.tol = rtol; o.mg_agg = 0;
            auto s = sdotplan::linear_solver( sdotplan::Lin::MG, SI( 0 ), 2, o );
            for ( int f = 0; f < nf; ++f ) {
                std::vector<double> d;
                s->solves( Ls[ f ], bs[ f ], d );
                const double c0 = now_s(); w = std::max( w, true_residual( Ls[ f ], bs[ f ], d ) ); t_check += now_s() - c0;
            }
            t_setup = s->st.t_hierarchy + s->st.t_build; it_sum = s->st.nb_iter;
        } else {
            for ( int f = 0; f < nf; ++f ) {
                const Laplacian &L = Ls[ f ];
                std::vector<double> d;
                if ( meth == "tent" ) {
                    const double ts = now_s();
                    FakeEv ev; to_grid( L, ev );
                    grid::Operator op; op.bind( ev );
                    grid::TensorPrecond M; M.par = par;
                    if ( const char *e = std::getenv( "TENT_PW" ) ) M.pw = std::atof( e );
                    if ( const char *e = std::getenv( "TENT_C" ) ) M.c = std::atof( e );
                    M.build( op );
                    t_setup += now_s() - ts;               // ( the rebuild of the stencil from the CSR included: the solver gets it for free )
                    const int N = ev.N, P = N + 2;
                    std::vector<grid::T> rhs( size_t( P ) * P, 0 ), dx( size_t( P ) * P, 0 );
                    double mb = 0; for ( SI i = 0; i < L.n; ++i ) mb += bs[ f ][ i ]; mb /= double( L.n );
                    for ( int a = 0; a < N; ++a ) for ( int b = 0; b < N; ++b ) rhs[ ( a + 1 ) * P + b + 1 ] = bs[ f ][ SI( a ) * N + b ] - mb;
                    it_sum += grid::pcg_fused( op, M, rhs, dx, rtol, 100000, par );
                    d.resize( L.n );
                    for ( int a = 0; a < N; ++a ) for ( int b = 0; b < N; ++b ) d[ SI( a ) * N + b ] = dx[ ( a + 1 ) * P + b + 1 ];
                } else if ( meth == "jacobi" ) {
                    it_sum += pcg_jacobi( L, bs[ f ], d, rtol, par );
                } else if ( meth == "boxmg" ) {
                    const double ts = now_s();
                    BoxMG B; if ( const char *e = std::getenv( "BOXMG_NU" ) ) B.nu = std::atoi( e ); if ( const char *e = std::getenv( "BOXMG_SMOOTH" ) ) B.smoother = std::atoi( e );
                    B.build( L, par );
                    t_setup += now_s() - ts;
                    if ( std::getenv( "BOXMG_TEST" ) && f == 0 ) {      // the V-cycle alone, stationary, on the lumped operator: its rate
                        BoxMG::Level &l0 = B.lv[ 0 ];
                        std::vector<double> bb( bs[ f ] ), xx( L.n, 0 ), rr( L.n ), zz( L.n );
                        double m0 = 0; for ( double v : bb ) m0 += v; m0 /= double( L.n ); for ( double &v : bb ) v -= m0;
                        std::fprintf( stderr, "levels %d:", int( B.lv.size() ) ); for ( auto &l : B.lv ) std::fprintf( stderr, " %dx%d", l.na, l.nb ); std::fprintf( stderr, "\n" );
                        double prev = 0;
                        for ( int k = 0; k < 15; ++k ) {
                            l0.x = xx; l0.b = bb; B.residual( l0 ); rr = l0.r;
                            double nr = 0; for ( double v : rr ) nr += v * v; nr = std::sqrt( nr );
                            std::fprintf( stderr, "  it %d |r| %.3e rate %.3f\n", k, nr, prev ? nr / prev : 0.0 ); prev = nr;
                            B.apply( rr.data(), zz.data() );
                            for ( SI i = 0; i < L.n; ++i ) xx[ i ] += zz[ i ];
                        }
                    }
                    it_sum += pcg_boxmg( L, B, bs[ f ], d, rtol, par );
                } else if ( meth == "tentbox" ) {
                    const double ts = now_s();
                    TentBox T; if ( const char *e = std::getenv( "TENTBOX_PW" ) ) T.pw = std::atof( e ); if ( const char *e = std::getenv( "TENTBOX_SCHEME" ) ) T.scheme = std::atoi( e ); if ( const char *e = std::getenv( "TENTBOX_ALPHA" ) ) T.alpha = std::atof( e ); if ( const char *e = std::getenv( "TENTBOX_DMODE" ) ) T.dmode = std::atoi( e );
                    if ( const char *e = std::getenv( "TENTBOX_BETA" ) ) T.beta = std::atof( e ); if ( const char *e = std::getenv( "TENTBOX_OMEGA" ) ) T.omega = std::atof( e ); if ( const char *e = std::getenv( "TENTBOX_BAND" ) ) T.band = std::atoi( e ); if ( const char *e = std::getenv( "TENTBOX_FINE" ) ) T.fine = std::atoi( e );
                    T.build( L, par );
                    t_setup += now_s() - ts;
                    it_sum += pcg_prec( L, [&]( const double *r, double *z ) { T.apply( L, r, z ); }, bs[ f ], d, rtol, par );
                } else if ( meth == "spread" ) {
                    const double ts = now_s();
                    Spread S; S.build( L, par );
                    t_setup += now_s() - ts;
                    it_sum += mpcg_spread( L, S, bs[ f ], d, rtol, par );
                } else { std::fprintf( stderr, "unknown method\n" ); return 1; }
                const double c0 = now_s(); w = std::max( w, true_residual( L, bs[ f ], d ) ); t_check += now_s() - c0;
            }
        }
        const double t = now_s() - t0 - t_check;
        if ( t < best ) { best = t; best_setup = t_setup; worst = w; its = it_sum; }
    }
    std::printf( "JSON {\"method\": \"%s\", \"n\": %lld, \"systems\": %d, \"threads\": %d, \"rtol\": %.1e, \"t_total\": %.6f, \"t_setup\": %.6f, \"its\": %ld, \"true_rel\": %.3e}\n",
                 meth.c_str(), (long long) Ls[ 0 ].n, nf, cpu_thread_pool().nb_workers(), rtol, best, best_setup, its, worst );
    return 0;
}
