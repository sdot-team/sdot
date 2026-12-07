// THE DOMAIN UNIT of the linear solvers ( see `Linear.h` ): compiled once per
// compiler, linked by the kernels that name `sdot/sdotplan/Linear.cpp` in their `sources`.
// Eigen is the one that loom downloads for the kernels that link this unit ( `externals = [ "eigen" ]`,
// see `loom/compilation/externals.py` ), or failing that the system's ( `<eigen3/...>` ); what is missing is
// simply not offered. No OpenMP anywhere: the parallel loops run on loom's thread pool.

#include "Linear.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <tuple>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#if defined( __APPLE__ )
#  include <sys/types.h>
#  include <sys/sysctl.h>
#endif

#if __has_include( <Eigen/SparseCholesky> )
#  define SDOT_EIGEN 1
#  include <Eigen/SparseCholesky>
#  include <Eigen/SparseCore>
#elif __has_include( <eigen3/Eigen/SparseCholesky> )
#  define SDOT_EIGEN 1
#  include <eigen3/Eigen/SparseCholesky>
#  include <eigen3/Eigen/SparseCore>
#endif

#include "Multigrid.h"                   // the in-house multigrid: needs the Eigen switch above

namespace sdot {
namespace sdotplan {

static double now() {
    using namespace std::chrono;
    return duration<double>( steady_clock::now().time_since_epoch() ).count();
}

// ---- the conjugate gradient, always there ---------------------------------------------------------

/// Jacobi-preconditioned CG on the full system, the gauge held by projecting `d_0 = 0`:
/// we solve on the unknowns `1 .. n-1`, reading the full matrix and ignoring column 0.
struct Cg : LinearSolver {
    double tol = 1e-12;
    int    maxit = 20000;

    const char *name() const override { return "conjugate gradient ( Jacobi )"; }

    bool solves( const Laplacian &L, const std::vector<double> &b, std::vector<double> &d ) override {
        const SI n = L.n;
        const double t0 = now();
        std::vector<double> r( n ), z( n ), p( n ), q( n );
        d.assign( n, 0.0 );
        auto product = [&]( const std::vector<double> &x, std::vector<double> &y ) {
            L.product( x.data(), y.data() );
            y[ 0 ] = 0;
        };
        // ( `row_scale`: the weights of the stopping norm, see `LinearSolver`; the absolute `floor` stays on the plain norm )
        const std::vector<double> *rs = row_scale && SI( row_scale->size() ) == n ? row_scale : nullptr;
        auto iw = [&]( SI i ) { if ( ! rs ) return 1.0; const double s = ( *rs )[ i ]; return s > 0 ? 1 / ( s * s ) : 0.0; };
        double nb = 0, nbw = 0;
        for ( SI i = 1; i < n; ++i ) { r[ i ] = b[ i ]; nb += r[ i ] * r[ i ]; nbw += r[ i ] * r[ i ] * iw( i ); }
        r[ 0 ] = 0;
        nb = std::sqrt( nb );
        nbw = std::sqrt( nbw );
        last_residual = nb;
        if ( ! ( nb > 0 ) || nb <= floor ) { st.t_res += now() - t0; return true; }   // ( `floor`: see `LinearSolver` )
        const double rtol = rs ? ( rel_tol > 0 ? rel_tol : tol ) : std::max( rel_tol > 0 ? rel_tol : tol, floor / nb );
        double rz = 0;
        for ( SI i = 1; i < n; ++i ) { z[ i ] = r[ i ] / L.dia[ i ]; p[ i ] = z[ i ]; rz += r[ i ] * z[ i ]; }
        double err = 1;
        int it = 0;
        for ( ; it < ( max_iter > 0 ? max_iter : maxit ); ++it ) {
            product( p, q );
            double pq = 0;
            for ( SI i = 1; i < n; ++i ) pq += p[ i ] * q[ i ];
            if ( ! ( pq > 0 ) ) break;
            const double alpha = rz / pq;
            double nr = 0, nrw = 0;
            for ( SI i = 1; i < n; ++i ) { d[ i ] += alpha * p[ i ]; r[ i ] -= alpha * q[ i ]; nr += r[ i ] * r[ i ]; if ( rs ) nrw += r[ i ] * r[ i ] * iw( i ); }
            err = rs && nbw > 0 ? std::sqrt( nrw ) / nbw : std::sqrt( nr ) / nb;
            last_residual = std::sqrt( nr );
            if ( err <= rtol || ( floor > 0 && last_residual <= floor ) ) break;
            double rz2 = 0;
            for ( SI i = 1; i < n; ++i ) { z[ i ] = r[ i ] / L.dia[ i ]; rz2 += r[ i ] * z[ i ]; }
            const double beta = rz2 / rz;
            rz = rz2;
            for ( SI i = 1; i < n; ++i ) p[ i ] = z[ i ] + beta * p[ i ];
        }
        st.nb_iter += it;
        st.worst = std::max( st.worst, err );
        st.t_res += now() - t0;
        return err < 1;
    }
};

// ---- Eigen ----------------------------------------------------------------------------------------

#ifdef SDOT_EIGEN
struct Cholesky : LinearSolver {
    using SpM = Eigen::SparseMatrix<double>;
    Eigen::SimplicialLDLT<SpM, Eigen::Lower, Eigen::AMDOrdering<int>> so;
    std::vector<SI> pattern;         ///< the pattern of the last symbolic analysis

    const char *name() const override { return "sparse Cholesky ( Eigen LDLT, AMD )"; }

    /// THE PATTERN BARELY MOVES: a few edges per iteration at the start, zero at the end, whereas
    /// the renumbering and the symbolic analysis cost a third of the factorization. They are
    /// redone ONLY when the pattern has changed -- compared as is, one linear pass.
    bool solves( const Laplacian &L, const std::vector<double> &b, std::vector<double> &d ) override {
        const SI n = L.n, m = n - 1;
        const double t0 = now();
        std::vector<Eigen::Triplet<double>> tri;
        tri.reserve( size_t( L.row[ n ] ) / 2 + n );
        for ( SI i = 1; i < n; ++i ) {
            tri.emplace_back( int( i - 1 ), int( i - 1 ), L.dia[ i ] );
            for ( SI k = L.row[ i ]; k < L.row[ i + 1 ]; ++k ) {
                const SI j = L.col[ k ];
                if ( j >= 1 && j < i )                   // the LOWER triangle only
                    tri.emplace_back( int( i - 1 ), int( j - 1 ), -L.c[ k ] );
            }
        }
        SpM A( m, m );
        A.setFromTriplets( tri.begin(), tri.end() );
        const double t1 = now();
        st.t_build += t1 - t0;

        std::vector<SI> new_pattern( A.outerIndexPtr(), A.outerIndexPtr() + m + 1 );
        new_pattern.insert( new_pattern.end(), A.innerIndexPtr(), A.innerIndexPtr() + A.nonZeros() );
        if ( new_pattern != pattern ) {
            so.analyzePattern( A );
            pattern.swap( new_pattern );
            ++st.nb_hierarchies;
        }
        const double t2 = now();
        st.t_hierarchy += t2 - t1;

        so.factorize( A );
        if ( so.info() != Eigen::Success ) { st.t_res += now() - t2; return false; }
        Eigen::VectorXd rb( m );
        for ( SI i = 1; i < n; ++i )
            rb[ i - 1 ] = b[ i ];
        const Eigen::VectorXd sol = so.solve( rb );
        st.t_res += now() - t2;
        if ( so.info() != Eigen::Success )
            return false;

        d.assign( n, 0.0 );
        for ( SI i = 1; i < n; ++i )
            d[ i ] = sol[ i - 1 ];
        return true;
    }
};
#endif

// ---- the components of the graph ------------------------------------------------------------------

/// THE LAGUERRE GRAPH MAY FALL APART: a cell whose facets all cross a region where the density is zero ( an island of lit pixels
/// in the black, image correlation 2026-11-27 ) has no coupling left, and so has a group of cells that only touch each other. The
/// laplacian then has one constant per COMPONENT in its kernel, not one in all, and the mass of such a component does not move with
/// its weights: a right-hand side that is not zero on it has no solution. The multigrid, which takes the constants as the kernel,
/// diverged there ( NaN derivatives ), the Cholesky and the CG returned a meaningless value for the island.
///
/// This wrapper finds the components ( `c_ij > 0` ) at each solve, in one pass. One component: the solver of the method, as is. More:
/// the solver of the method on the component of seed 0 ( the gauge `d_0 = 0` stays its own ), renumbered; each other component on
/// its own, its right-hand side made consistent ( its mean removed: the least squares solution ) and its mean set to zero ( its
/// weights are known up to a constant, which changes no cell ) -- by a Jacobi CG, an isolated cell getting `d = 0`.
struct ByComponents : LinearSolver {
    std::unique_ptr<LinearSolver> inner;
    std::vector<SI>     rank_of;                     ///< ( `order` ) the tree ranks of the whole system
    std::vector<SI>     inner_ranks;                 ///< what `inner` was last ordered with
    std::vector<SI>     parent, comp, sub;
    Laplacian           Lm, Ls;                      ///< the component of seed 0, and the current other one
    std::vector<double> bs, ds, ss;
    const double       *src = nullptr;               ///< the values of the last matrix whose components were found ...
    SI                  src_n = -1;                  ///< ... its size
    bool                src_one = true;              ///< ... and whether it was one component

    explicit ByComponents( std::unique_ptr<LinearSolver> s ) : inner( std::move( s ) ) {}
    const char *name() const override { return inner->name(); }
    void order( const std::vector<SI> &r ) override { rank_of = r; inner_ranks = r; inner->order( r ); }
    bool wants_rank( SI n ) const override { return inner->wants_rank( n ); }

    SI find( SI i ) { while ( parent[ i ] != i ) i = parent[ i ] = parent[ parent[ i ] ]; return i; }

    /// `out`, the laplacian of the seeds `ids` ( increasing ), renumbered `0 .. size - 1` ( `sub` holds the new numbers ). Its arrays
    /// are NEW ones, allocated before the old ones are freed: the multigrid knows a correction of the same matrix by their address
    void restrict_to( const Laplacian &L, const std::vector<SI> &ids, Laplacian &out ) {
        const SI m = SI( ids.size() );
        std::vector<SI> row( m + 1, 0 ), col;
        std::vector<double> c, dia( m );
        for ( SI a = 0; a < m; ++a ) {
            const SI i = ids[ a ];
            double s = 0;
            for ( SI k = L.row[ i ]; k < L.row[ i + 1 ]; ++k ) {
                const SI j = L.col[ k ];
                if ( j < 0 || j >= L.n || ! ( L.c[ k ] > 0 ) ) continue;
                col.push_back( sub[ j ] );
                c.push_back( L.c[ k ] );
                s += L.c[ k ];
            }
            row[ a + 1 ] = SI( col.size() );
            dia[ a ] = s > 0 ? s : 1;
        }
        out.n = m;
        out.row.swap( row ); out.col.swap( col ); out.c.swap( c ); out.dia.swap( dia );
    }

    bool solves( const Laplacian &L, const std::vector<double> &b, std::vector<double> &d ) override {
        const SI n = L.n;
        // a correction ( under a `floor` ) solves again the matrix of the solve it corrects ( the sweeps of `Groups.h`, as `Mg::solves`
        // knows it ): its components are those of the last pass. Otherwise one union-find pass, each edge once ( the pattern is
        // symmetric: `Laplacian::symmetrize` )
        bool one;
        if ( floor > 0 && L.c.data() == src && n == src_n )
            one = src_one;
        else {
            parent.resize( n );
            for ( SI i = 0; i < n; ++i ) parent[ i ] = i;
            for ( SI i = 0; i < n; ++i )
                for ( SI k = L.row[ i ]; k < L.row[ i + 1 ]; ++k ) {
                    const SI j = L.col[ k ];
                    if ( j <= i || j >= n || ! ( L.c[ k ] > 0 ) ) continue;
                    const SI a = find( i ), e = find( j );
                    if ( a != e ) parent[ std::max( a, e ) ] = std::min( a, e );
                }
            one = true;
            for ( SI i = 0; i < n && one; ++i ) one = find( i ) == 0;
            src = L.c.data(); src_n = n; src_one = one;
        }

        inner->floor = floor;
        inner->rel_tol = rel_tol;
        inner->max_iter = max_iter;
        inner->row_scale = row_scale;
        bool ok;
        if ( one ) {
            if ( inner_ranks != rank_of ) { inner_ranks = rank_of; inner->order( rank_of ); }
            ok = inner->solves( L, b, d );
        } else {
            // the component of seed 0, with the solver of the method
            // ( a laplacian BY RANK, `Laplacian::rk`: its rows are ranks, read by seed through `seed_of`; the rows of a component in
            // increasing order are then already in the tree order )
            comp.resize( n );
            for ( SI i = 0; i < n; ++i ) comp[ i ] = find( i );
            const SI c0 = comp[ L.row_of( 0 ) ];       // the component of seed 0
            std::vector<SI> ids;
            sub.assign( n, -1 );
            for ( SI i = 0; i < n; ++i ) if ( comp[ i ] == c0 ) { sub[ i ] = SI( ids.size() ); ids.push_back( i ); }
            restrict_to( L, ids, Lm );
            if ( L.rk ) {
                std::vector<SI> ranks( ids.size() );
                for ( SI a = 0; a < SI( ids.size() ); ++a ) ranks[ a ] = a;
                if ( ranks != inner_ranks ) { inner_ranks = ranks; inner->order( ranks ); }
            } else if ( ! rank_of.empty() ) {            // ( the tree order of its seeds, renumbered `0 ..`: the aggregation of the multigrid )
                std::vector<SI> by_rank( ids.size() ), ranks( ids.size() );
                for ( SI a = 0; a < SI( ids.size() ); ++a ) by_rank[ a ] = a;
                std::sort( by_rank.begin(), by_rank.end(), [&]( SI x, SI y ) { return rank_of[ ids[ x ] ] < rank_of[ ids[ y ] ]; } );
                for ( SI r = 0; r < SI( ids.size() ); ++r ) ranks[ by_rank[ r ] ] = r;
                if ( ranks != inner_ranks ) { inner_ranks = ranks; inner->order( ranks ); }
            }
            bs.resize( ids.size() );
            for ( SI a = 0; a < SI( ids.size() ); ++a ) bs[ a ] = b[ L.seed_of( ids[ a ] ) ];
            if ( row_scale ) {                           // ( the scales of its rows, renumbered as `bs` )
                ss.resize( ids.size() );
                for ( SI a = 0; a < SI( ids.size() ); ++a ) ss[ a ] = ( *row_scale )[ L.seed_of( ids[ a ] ) ];
                inner->row_scale = &ss;
            }
            ok = inner->solves( Lm, bs, ds );
            inner->row_scale = nullptr;
            d.assign( n, 0.0 );
            // the gauge is seed 0's ( by rank, its row is not the first of the component: shifted, a constant of the component's kernel )
            const double g0 = L.rk ? ds[ sub[ L.row_of( 0 ) ] ] : 0.0;
            for ( SI a = 0; a < SI( ids.size() ); ++a ) d[ L.seed_of( ids[ a ] ) ] = ds[ a ] - g0;

            // the other components, one by one ( an isolated cell: `d = 0` )
            std::vector<std::vector<SI>> others;
            std::vector<SI> slot( n, -1 );
            for ( SI i = 0; i < n; ++i ) {
                if ( comp[ i ] == c0 ) continue;
                SI &s = slot[ comp[ i ] ];
                if ( s < 0 ) { s = SI( others.size() ); others.emplace_back(); }
                others[ s ].push_back( i );
            }
            Cg cg;
            for ( const auto &o : others ) {
                if ( o.size() < 2 ) continue;
                for ( SI a = 0; a < SI( o.size() ); ++a ) sub[ o[ a ] ] = a;
                restrict_to( L, o, Ls );
                double mean = 0;
                for ( SI i : o ) mean += b[ L.seed_of( i ) ];
                mean /= double( o.size() );
                bs.resize( o.size() );
                for ( SI a = 0; a < SI( o.size() ); ++a ) bs[ a ] = b[ L.seed_of( o[ a ] ) ] - mean;
                if ( ! cg.solves( Ls, bs, ds ) ) ok = false;
                double dm = 0;
                for ( double v : ds ) dm += v;
                dm /= double( o.size() );
                for ( SI a = 0; a < SI( o.size() ); ++a ) d[ L.seed_of( o[ a ] ) ] = ds[ a ] - dm;
            }
        }
        st = inner->st;
        last_residual = inner->last_residual;
        return ok;
    }
};

// ---- the choice -----------------------------------------------------------------------------------

int available_linear_methods() {
    int res = ( 1 << int( Lin::CG ) ) | ( 1 << int( Lin::MG ) );
#ifdef SDOT_EIGEN
    res |= 1 << int( Lin::CHOLESKY );
#endif
    return res;
}

/// the memory the machine can still give ( bytes; 0: unknown )
static double available_memory() {
#if defined( __linux__ )
    if ( FILE *f = std::fopen( "/proc/meminfo", "r" ) ) {
        char line[ 256 ];
        double kb = 0;
        while ( std::fgets( line, sizeof line, f ) )
            if ( std::sscanf( line, "MemAvailable: %lf kB", &kb ) == 1 )
                break;
        std::fclose( f );
        return kb * 1024;
    }
    return 0;
#elif defined( __APPLE__ )
    std::uint64_t bytes = 0;
    std::size_t size = sizeof bytes;
    return sysctlbyname( "hw.memsize", &bytes, &size, nullptr, 0 ) == 0 ? 0.5 * double( bytes ) : 0;   // no "available" there: half of it
#else
    return 0;
#endif
}

/// the peak memory of the sparse Cholesky on a 2D laplacian of `n` seeds: the factor of a planar graph under the AMD ordering
/// is O( n log n ) ( measured, `CHOLESKY_BYTES_PER_NLOGN` ); in 3D it grows like n^(4/3) ( rough upper bound )
static double cholesky_bytes( SI n, int dim ) {
    constexpr double CHOLESKY_BYTES_PER_NLOGN = 40.0;   // measured ~35 ( peak RSS, 2D uniform, n = 1e6 )
    if ( dim >= 3 )
        return 60.0 * std::pow( double( n ), 4.0 / 3.0 );
    return CHOLESKY_BYTES_PER_NLOGN * double( n ) * std::log2( double( std::max<SI>( n, 2 ) ) );
}

/// the Cholesky is there, and fits in the memory ( at most half of what is available )
static bool cholesky_fits( SI n, int dim ) {
#ifdef SDOT_EIGEN
    const double have = available_memory();
    return have <= 0 || cholesky_bytes( n, dim ) <= 0.5 * have;
#else
    (void) n; (void) dim;
    return false;
#endif
}

static std::unique_ptr<LinearSolver> bare_linear_solver( Lin method, SI n, int dim, const LinearOptions &opts ) {
    // AUTO = THE MULTIGRID, any dimension, size and thread count ( lmo, 2026-12-01, whole 2D solves on ONE thread, linear part,
    // Cholesky / multigrid: n = 1e4 within +-0.24 s either way, 3e4 0.81-0.92, 1e5 0.46-0.79, 3e5 0.22-0.54, 6e5 0.07-0.39, its peak
    // RSS 4-17 % lower; the Cholesky won only on the dumped `lines` 1e5 system, by 28 %; on several threads and in 3D the multigrid
    // wins by far ). The Cholesky stays an option: exact, for tiny systems and tests.
    if ( method == Lin::AUTO )
        method = Lin::MG;
    if ( method == Lin::CHOLESKY && ! cholesky_fits( n, dim ) )
        method = Lin::MG;
    if ( method == Lin::MG ) {
        auto res = std::make_unique<Mg>();
        // ONE AGGRESSIVE LEVEL in 3D: the same time and a third less memory ( `Multigrid.h` ); in 2D an option ( slower, lighter )
        res->agg_levels = opts.mg_agg >= 0 ? opts.mg_agg : dim >= 3 ? 1 : 0;
        if ( opts.tol > 0 ) res->tol = opts.tol;
        if ( opts.mg_recycle >= 0 ) res->recycle = opts.mg_recycle;
        if ( opts.mg_nu > 0 ) res->nu = opts.mg_nu;
        if ( opts.mg_stop > 0 ) res->stop = opts.mg_stop;
        if ( opts.mg_rebuild > 0 ) res->rebuild = opts.mg_rebuild;
        return res;
    }
#ifdef SDOT_EIGEN
    if ( method == Lin::CHOLESKY ) return std::make_unique<Cholesky>();
#endif
    auto res = std::make_unique<Cg>();
    if ( opts.tol > 0 ) res->tol = opts.tol;
    return res;
}

/// the solver of `method`, behind `ByComponents` ( a graph that falls apart )
std::unique_ptr<LinearSolver> linear_solver( Lin method, SI n, int dim, const LinearOptions &opts ) {
    return std::make_unique<ByComponents>( bare_linear_solver( method, n, dim, opts ) );
}

} // namespace sdotplan
} // namespace sdot
