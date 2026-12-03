// SDOT'S OWN CPU SOLVERS ( `sdotplan/Linear.cpp`: the multigrid, Eigen's Cholesky ) on the dumped systems, as the reference of the
// PETSc benchmark. One JSON line per run.
//   ./linref single <mg|chol> <dim> <tol> <reps> file.bin
//   ./linref seq    <mg|chol> <dim> <tol> <reps> file0.bin file1.bin ...      ( one solver along the sequence: reuse and recycling )
// `amg` and `mg` are both the multigrid ( classical coarsening; one aggressive level by default in 3D, as `linear_solver()` sets it ).
// Arguments `key=value` among the files set the multigrid's fields: nu, cheb, theta, pmax, rebuild, recycle, stop, fused, fuse, agg,
// aggpmax, aggpaths. They reach the `Mg` UNDER the `ByComponents` wrapper that `linear_solver()` returns ( `mg_of` ): before
// 2026-12-01 a plain `dynamic_cast<Mg *>` of the wrapper failed and every setting was silently ignored.
#include <sdot/sdotplan/Linear.cpp>
#include <cstdio>
#include <algorithm>
#include <cstring>
#include <string>
#include <malloc.h>
using namespace sdot; using namespace sdot::sdotplan;

/// ( `fuse` exists only in newer `Multigrid.h`: the benchmark builds against older copies too )
template<class M> static void set_fuse( M &m, bool v ) { if constexpr ( requires { m.fuse; } ) m.fuse = v; else (void) v; }

/// the multigrid behind what `linear_solver()` returns ( a `ByComponents` around it ), or null
static Mg *mg_of( LinearSolver *s ) {
    if ( auto *bc = dynamic_cast<ByComponents *>( s ) ) s = bc->inner.get();
    return dynamic_cast<Mg *>( s );
}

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
/// `VmHWM` ( the peak since the last `reset_peak` ) or `VmRSS`, in MB
static double status_mb( const char *key ) {
    FILE *f = std::fopen( "/proc/self/status", "r" );
    char line[ 256 ]; double kb = 0;
    while ( f && std::fgets( line, sizeof line, f ) )
        if ( ! std::strncmp( line, key, std::strlen( key ) ) ) kb = std::atof( line + std::strlen( key ) );
    if ( f ) std::fclose( f );
    return kb / 1024;
}
static double rss() { return status_mb( "VmHWM:" ); }
/// the peak restarts from what is resident now ( the loading's temporaries are not the solver's )
static double reset_peak() { malloc_trim( 0 ); if ( FILE *f = std::fopen( "/proc/self/clear_refs", "w" ) ) { std::fputs( "5", f ); std::fclose( f ); } return status_mb( "VmRSS:" ); }

/// the true relative residual, the right-hand side projected ( sum 0 )
static double residual( const Laplacian &L, const std::vector<double> &b, const std::vector<double> &d ) {
    double m = 0; for ( double v : b ) m += v; m /= double( L.n );
    double nr = 0, nb = 0;
    for ( SI i = 0; i < L.n; ++i ) {
        double s = L.dia[ i ] * d[ i ];
        for ( SI k = L.row[ i ]; k < L.row[ i + 1 ]; ++k ) s -= L.c[ k ] * d[ L.col[ k ] ];
        nr += ( b[ i ] - m - s ) * ( b[ i ] - m - s ); nb += ( b[ i ] - m ) * ( b[ i ] - m );
    }
    return std::sqrt( nr / nb );
}

int main( int argc, char **argv ) {
    if ( argc < 7 ) return 1;
    const bool seq = ! std::strcmp( argv[ 1 ], "seq" );
    const Lin meth = ! std::strcmp( argv[ 2 ], "chol" ) ? Lin::CHOLESKY : Lin::MG;
    const int dim = std::atoi( argv[ 3 ] ), reps = std::atoi( argv[ 5 ] );
    LinearOptions o; o.tol = std::atof( argv[ 4 ] );
    std::vector<const char *> files;
    std::vector<std::pair<std::string,double>> kv;
    for ( int i = 6; i < argc; ++i ) {
        if ( const char *eq = std::strchr( argv[ i ], '=' ) ) kv.emplace_back( std::string( argv[ i ], size_t( eq - argv[ i ] ) ), std::atof( eq + 1 ) );
        else files.push_back( argv[ i ] );
    }
    auto make = [&]() -> std::unique_ptr<LinearSolver> {
        auto s = linear_solver( meth, SI( 0 ), dim, o );
        if ( Mg *m = mg_of( s.get() ) ) {
            for ( auto &[ k, v ] : kv ) {
                if      ( k == "nu" ) m->nu = int( v );
                else if ( k == "cheb" ) m->cheb = v;
                else if ( k == "theta" ) m->theta = v;
                else if ( k == "pmax" ) m->pmax = int( v );
                else if ( k == "rebuild" ) m->rebuild = int( v );
                else if ( k == "recycle" ) m->recycle = int( v );
                else if ( k == "stop" ) m->stop = int( v );
                else if ( k == "fused" ) m->fused = v != 0;
                else if ( k == "fuse" ) set_fuse( *m, v != 0 );
                else if ( k == "agg" ) m->agg_levels = int( v );
                else if ( k == "aggpmax" ) m->agg_pmax = int( v );
                else if ( k == "aggpaths" ) m->agg_paths = int( v );
                else { std::fprintf( stderr, "unknown setting %s\n", k.c_str() ); std::exit( 1 ); }
            }
        }
        return s;
    };
    const int nf = int( files.size() );
    std::vector<Laplacian> Ls( nf ); std::vector<std::vector<double>> bs( nf );
    for ( int i = 0; i < nf; ++i ) if ( ! load( files[ i ], Ls[ i ], bs[ i ] ) ) { std::printf( "JSON {\"error\": \"cannot load\"}\n" ); return 1; }
    // `shuffle=1`: the unknowns renumbered at random ( a cloud in the order of its identifiers, as the CPU Newton gives them ), `shuffle=2`:
    // the mean | i - j | of the entries printed ( the locality of the numbering ), nothing changed
    std::vector<SI> tree;                                // ( `shuffle=1`: rank of each new index = its index before the shuffle, the tree order )
    for ( auto &[ k, v ] : kv ) if ( k == "shuffle" && v > 0 ) {
        for ( int f = 0; f < nf; ++f ) {
            Laplacian &L = Ls[ f ];
            double sd = 0; for ( SI i = 0; i < L.n; ++i ) for ( SI e = L.row[ i ]; e < L.row[ i + 1 ]; ++e ) sd += std::fabs( double( L.col[ e ] - i ) );
            if ( f == 0 ) std::fprintf( stderr, "LOCALITY mean |i-j| %.1f ( n %lld )\n", sd / double( L.row[ L.n ] ), (long long) L.n );
            if ( v < 2 ) {
                std::vector<SI> p( L.n ); for ( SI i = 0; i < L.n; ++i ) p[ i ] = i;
                std::uint64_t x = 12345; for ( SI i = L.n - 1; i > 0; --i ) { x = x * 6364136223846793005ull + 1442695040888963407ull; std::swap( p[ i ], p[ ( x >> 17 ) % std::uint64_t( i + 1 ) ] ); }
                // new index of old row i: p[ i ]
                Laplacian M; M.n = L.n; M.row.assign( L.n + 1, 0 ); M.dia.resize( L.n ); std::vector<double> nb( L.n );
                std::vector<SI> inv( L.n ); for ( SI i = 0; i < L.n; ++i ) inv[ p[ i ] ] = i;
                if ( f == 0 ) tree = inv;
                for ( SI ni = 0; ni < L.n; ++ni ) M.row[ ni + 1 ] = M.row[ ni ] + ( L.row[ inv[ ni ] + 1 ] - L.row[ inv[ ni ] ] );
                M.col.resize( M.row[ L.n ] ); M.c.resize( M.row[ L.n ] );
                for ( SI ni = 0; ni < L.n; ++ni ) {
                    const SI i = inv[ ni ]; SI q = M.row[ ni ];
                    std::vector<std::pair<SI,double>> r;
                    for ( SI e = L.row[ i ]; e < L.row[ i + 1 ]; ++e ) r.emplace_back( p[ L.col[ e ] ], L.c[ e ] );
                    std::sort( r.begin(), r.end() );
                    for ( auto &[ c, w ] : r ) { M.col[ q ] = c; M.c[ q ] = w; ++q; }
                    M.dia[ ni ] = L.dia[ i ]; nb[ ni ] = bs[ f ][ i ];
                }
                L = std::move( M ); bs[ f ] = nb;
            }
        }
    }
    kv.erase( std::remove_if( kv.begin(), kv.end(), []( auto &q ) { return q.first == "shuffle"; } ), kv.end() );
    const SI n = Ls[ 0 ].n;
    std::vector<SI> id( n ); for ( SI i = 0; i < n; ++i ) id[ i ] = i;
    if ( SI( tree.size() ) == n ) id = tree;
    const double base = reset_peak();
    std::string levels;
    double best = 1e300, bh = 0, br = 0, bb = 0, worst = 0; int its = 0;
    for ( int r = 0; r < reps; ++r ) {
        auto s = make();
        if ( meth == Lin::MG ) s->order( id );
        double w = 0;
        const double t0 = now();
        double checks = 0;
        for ( int i = 0; i < nf; ++i ) {
            std::vector<double> d;
            s->solves( Ls[ i ], bs[ i ], d );
            const double c0 = now();
            w = std::max( w, residual( Ls[ i ], bs[ i ], d ) );
            checks += now() - c0;
        }
        const double t = now() - t0 - checks;
        if ( Mg *m = mg_of( s.get() ) ) levels = m->levels() + " | " + m->profile();
        if ( t < best ) { best = t; bh = s->st.t_hierarchy; br = s->st.t_res; bb = s->st.t_build; worst = w; its = s->st.nb_iter; }
    }
    std::printf( "JSON {\"levels\": \"%s\", ", levels.c_str() );
    std::printf( "\"solver\": \"%s\", \"mode\": \"%s\", \"n\": %lld, \"threads\": %d, \"t_total\": %.6f, \"t_setup\": %.6f, \"t_solve\": %.6f, \"t_build\": %.6f, \"its\": %d, \"true_rel\": %.3e, \"mem_mb\": %.1f, \"reps\": %d}\n",
                 argv[ 2 ], seq ? "seq" : "single", (long long) n, cpu_thread_pool().nb_workers(), best, bh, br, bb, its, worst, rss() - base, reps );
}
