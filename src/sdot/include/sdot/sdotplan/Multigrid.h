#pragma once

// =====================================================================================
// THE IN-HOUSE MULTIGRID of the transport ( `Lin::MG` ), taken from `solvers_des_familles`
// ( `src/solver/Multigrille.h`, README § 17 ) and written for ONE job: the weighted graph
// laplacian of a power diagram, solved over and over along a Newton descent. Included by
// `Linear.cpp` ONLY ( it needs the OpenMP and Eigen switches that unit decides ).
//
// = The coarsening: classical ( PMIS + extended+i )
//
// The method of BoomerAMG ( hypre ) that PETSc's benchmark put first ( `bench/linear/petsc/README.md` ): 6 to 9 CG iterations
// per system where the old tree packets took 19 to 44.
// * STRENGTH: `j` strongly influences `i` when `c_ij >= theta max_k c_ik` ( `theta` 0.25 ).
// * PMIS chooses the C points: an undecided point whose measure ( how many points it influences, plus a hash of its rank in
//   `[ 0, 1 )` ) beats those of its undecided strong neighbours becomes C, and what strongly depends on a C becomes F. Two
//   parallel passes per round, each writing its own row: the same coarsening on any number of threads. HMIS ( a Ruge-Stuben
//   first pass in blocks of the tree before PMIS ) was tried: same iterations, denser levels, slower setup. Not kept.
// * EXTENDED+I interpolation: an F point interpolates from its strong C neighbours and those of its strong F neighbours
//   ( distance two: PMIS leaves F points side by side ), weak connections lumped on the diagonal. Truncated to the `pmax` ( 3 )
//   largest weights per row and RESCALED to sum to one: the constants stay in the range of `P`, so that `A_c = P^t A P` is
//   again a laplacian at every level.
// * THE GALERKIN PRODUCT is fused ( `fused` ): each coarse row is `sum_i P_ia ( A P )_i`, the rows of `A P` recomputed where
//   they are needed instead of stored ( hundreds of MB in 3D at 1e6, written by one thread: the setup did not scale ).
// * The coarse rows are denser ( operator complexity ~2 ): the coarsening goes down to `stop` ( 200 ) unknowns, so that the
//   bottom factorization stays cheap, and the double copies of the coarse levels are freed once built ( the cycle reads the
//   compact ones ).
// Whole Newton sequences of systems, node14 ( EPYC 7763 ), 2026-11-26, old tree packets -> classical: 2D 1e6 2.90 -> 1.03 s on 32
// cores, lines 0.75 -> 0.29, 3D 1e6 2.43 -> 1.70; on one core 2D 1e6 22.4 -> 6.8. The tree packets ( smoothed aggregation by
// `rank >> 3` ) and a CG preconditioned by block-Jacobi IC(0) were removed on 2026-12-01: on lmo ( dumped sequences, 1 / 8 threads )
// the packets were 2.2-3.2x slower in 2D for 22-33 % less memory and dominated by the aggressive level below in 3D; IC(0) was
// 1.5-27x slower ( its only win, 3D 1e5 at 32+ cores on node14, did not reproduce ).
//
// AGGRESSIVE LEVELS ( `agg_levels` ), BoomerAMG's `agg_nl`: PMIS again among the C points, connected by `agg_paths` ( 2 ) strong
// paths of length 2 or one strong edge, and a multipass interpolation ( each pass interpolates from the strong neighbours
// interpolated before ). The iterations double, but the setup is about halved and the hierarchy a third lighter. ONE aggressive
// level is THE DEFAULT IN 3D ( `linear_solver()` ): whole sequences on lmo, 2026-12-01, uniform 3D 1e6 8 threads 3.97 s / 870 MB ->
// 3.78 s / 519 MB, 1e5 and planes level in time, -33..-40 % memory. In 2D it is an OPTION ( `LinearOptions::mg_agg`, Tuning
// `mg_agg = 1` ): 1.3-1.8x slower for 17-25 % less memory. BoomerAMG keeps 10 iterations with it: its hybrid Gauss-Seidel smooths
// more than our Chebyshev step. An extended+i first pass of the multipass did not help ( tried ).
//
// = The smoother is a Chebyshev polynomial
//
// A polynomial of degree `nu` in `M^-1 A`, `M` = the spai0 diagonal ( `m_i = A_ii / sum_j A_ij^2`, the
// diagonal that best approximates `A^-1` in the Frobenius norm ), minimal on `[ lmax / 10, lmax ]` -- the
// part of the spectrum that the coarse level does not correct. `lmax` is BOUNDED, not guessed: Gershgorin
// on `M^-1 A`. Only matrix-vector products, so it is deterministic and a fixed linear operator ( the
// V-cycle is symmetric, as CG as outer iteration requires ). `nu = 1`: with the classical coarsening one step is the fastest
// ( whole sequences, 2D 1e6: 6.8 s against 9.4 for 3 steps on one core ), and in 3D a 15-entry row carries information far enough.
//
// = The bottom is SOLVED
//
// The coarsest level ( `<= stop` unknowns ) is factorized once per hierarchy by Eigen's sparse LDLT ( seed 0
// struck out: the operator `P A_red^-1 P^t` stays symmetric positive semi-definite, which CG accepts ). Without
// Eigen it is smoothed `bottom_sweeps` times.
//
// = Reused across the Newton iterations ( what makes it cheaper than AMGCL )
//
// * THE HIERARCHY serves `rebuild` ( 4 ) solves: between two Newton iterations the graph moves by a few
//   edges and a preconditioner need not be exact. Only the fine level is re-pointed at the new laplacian
//   and its smoothing coefficients recomputed.
// * THE SUBSPACE: the last `recycle` ( 2 ) solutions are kept and the next solve starts from
//   `x0 = U ( U^t A U )^-1 U^t b`, the best energy approximation in `span( U )` ( Galerkin projection;
//   `k` matrix-vector products and a dense `k x k` system ). Two vectors carry nearly all the information:
//   successive Newton directions span one or two useful degrees of freedom.
//
// = The gauge
//
// The solve is done in the zero-MEAN gauge ( the right-hand side is projected, the preconditioner
// output is centered ): it is symmetric, where striking out a row is not, and the constants are the kernel.
// What comes out is translated to `d[ 0 ] = 0`, the gauge the callers impose ( `w2 = w + t d`, then
// `w2[ 0 ] = 0` ): returning one gauge when the caller expects the other would maim a component and
// Newton stagnates at once ( measured by the old code ).
//
// = What differs from the old code
//
// * Only the winning variant is here: classical coarsening, Chebyshev, direct bottom. NOT ported ( research
//   that lost, README § 17 ): the unsmoothed aggregation, damped Jacobi and plain spai0 smoothing, the K-cycle.
// * The hierarchy and the recycled subspace are keyed on the size of the system, as in the old code; the tree
//   order is given by `LinearSolver::order( rank_of )` ( the rank of each user identifier ) instead of the
//   old `pd.ids` ( the inverse permutation ).
// * The loops run on loom's thread pool ( `mg_for` ), in contiguous slices: no OpenMP.
// =====================================================================================

#include "Linear.h"
#include "AmgRules.h"
#include <loom/support/kernels/CpuThreadPool.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <cstdio>
#include <cstdlib>
#ifndef _WIN32
    #include <sys/resource.h>
#endif

namespace sdot {
namespace sdotplan {

/// THE LOOPS run on loom's thread pool ( the one the kernels use: `SDOT_NB_THREADS`, `SDOT_PIN_THREADS` ), in CONTIGUOUS slices
/// -- one per worker, so that a thread stays in its region of the tree order. No OpenMP: the wheel needs no runtime for it.
static int mg_nb_threads() { return cpu_thread_pool().nb_workers(); }

/// the rows a worker gets at least: under it, waking one more worker costs more than its share of the work. A loop of `n`
/// rows runs on `n / MG_GRAIN` workers at most ( sequential under `2 MG_GRAIN` ): on a node of 128 cores, a multigrid of 1e4
/// unknowns on every worker took 7 ms per CG iteration, 0.45 ms on 8.
static constexpr SI MG_GRAIN = 1024;

/// the workers of a loop of `n` rows
static int mg_threads( SI n ) { return int( std::max<SI>( 1, std::min<SI>( mg_nb_threads(), n / MG_GRAIN ) ) ); }

/// THE PROFILE of the solves ( `SDOT_MG_PROFILE=1`, read once ): time and pool launches of every phase, per level, printed on
/// stderr as one `MGPROF {json}` line when the solver goes ( `Mg::profile_json` ). Off, it costs one predictable branch per phase.
struct MgProf {
    static bool on() { static const bool b = [] { const char *e = std::getenv( "SDOT_MG_PROFILE" ); return e && std::atoi( e ) != 0; }(); return b; }
    static inline long launches = 0;                 ///< loops given to the pool ( `T > 1` )
    static inline long serial = 0;                   ///< loops run by the caller alone
    static void count( int T ) { if ( on() ) ++( T > 1 ? launches : serial ); }
    /// the system time of the process ( all its threads ) and its minor page faults: what the kernel spends on first touches
    #ifdef _WIN32
    static void usage( double &sys, double &flt ) { sys = 0; flt = 0; }          // ( no getrusage: a diagnostic only )
    #else
    static void usage( double &sys, double &flt ) { rusage u; getrusage( RUSAGE_SELF, &u ); sys = double( u.ru_stime.tv_sec ) + 1e-6 * double( u.ru_stime.tv_usec ); flt = double( u.ru_minflt ); }
    #endif
};

/// `body( i, t )` for `i` in `[ 0, n )`, `t` being the worker ( `< mg_nb_threads()` ) that runs it
template<class F> static void mg_for( SI n, F &&body ) {
    const int T = mg_threads( n );
    MgProf::count( T );
    if ( T <= 1 ) {
        for ( SI i = 0; i < n; ++i )
            body( i, 0 );
        return;
    }
    cpu_thread_pool().run_threads( T, [&]( int t ) {
        const SI end = n * ( t + 1 ) / T;
        for ( SI i = n * t / T; i < end; ++i )
            body( i, t );
    } );
}

/// the sum / the maximum of `term( i )`, the partial results being combined in the order of the workers ( deterministic for a given count )
template<class F> static double mg_reduce( SI n, double init, F &&term, bool maximum ) {
    const int T = mg_threads( n );
    MgProf::count( T );
    std::vector<double> part( T, init );
    auto slice = [&]( int t ) {
        const SI end = n * ( t + 1 ) / T;
        double r = init;
        for ( SI i = n * t / T; i < end; ++i )
            r = maximum ? std::max( r, term( i ) ) : r + term( i );
        part[ t ] = r;
    };
    if ( T == 1 ) slice( 0 ); else cpu_thread_pool().run_threads( T, slice );
    double r = init;
    for ( double p : part )
        r = maximum ? std::max( r, p ) : r + p;
    return r;
}
template<class F> static double mg_sum( SI n, F &&term ) { return mg_reduce( n, 0.0, term, false ); }

/// `row[ 0 ] = 0`, `row[ i + 1 ] = row[ i ] + len( i )`: the slices' sums, then each slice from its offset ( two parallel passes )
template<class R, class F> static void mg_prefix( SI n, R *row, F &&len ) {
    const int T = mg_threads( n );
    MgProf::count( T );
    if ( T <= 1 ) {
        row[ 0 ] = 0;
        for ( SI i = 0; i < n; ++i ) row[ i + 1 ] = row[ i ] + R( len( i ) );
        return;
    }
    std::vector<R> part( T + 1, 0 );
    cpu_thread_pool().run_threads( T, [&]( int t ) {
        R s = 0;
        for ( SI i = n * t / T; i < n * ( t + 1 ) / T; ++i ) s += R( len( i ) );
        part[ t + 1 ] = s;
    } );
    for ( int t = 0; t < T; ++t ) part[ t + 1 ] += part[ t ];
    cpu_thread_pool().run_threads( T, [&]( int t ) {
        R s = part[ t ];
        for ( SI i = n * t / T; i < n * ( t + 1 ) / T; ++i ) { row[ i ] = s; s += R( len( i ) ); }
    } );
    row[ n ] = part[ T ];
}

/// `num[ at( k ) ] = ` the rank of `k` among the `k' <= k` that are `kept( at( k' ) )`, or -1; returns how many are kept. `at` is a
/// permutation of `[ 0, n )`. The numbering of the sequential loop, in two parallel passes.
template<class A, class K, class N> static SI mg_number( SI n, A &&at, K &&kept, N &num ) {
    const int T = mg_threads( n );
    std::vector<SI> part( T + 1, 0 );
    auto run = [&]( auto &&f ) { MgProf::count( T ); if ( T <= 1 ) f( 0 ); else cpu_thread_pool().run_threads( T, f ); };
    run( [&]( int t ) {
        SI s = 0;
        for ( SI k = n * t / T; k < n * ( t + 1 ) / T; ++k ) s += kept( at( k ) );
        part[ t + 1 ] = s;
    } );
    for ( int t = 0; t < T; ++t ) part[ t + 1 ] += part[ t ];
    run( [&]( int t ) {
        SI s = part[ t ];
        for ( SI k = n * t / T; k < n * ( t + 1 ) / T; ++k ) { const SI i = at( k ); num[ i ] = kept( i ) ? s++ : -1; }
    } );
    return part[ T ];
}

/// `K` sums in ONE pass: `term( i, acc )` adds row `i`'s terms to `acc[ 0 .. K )`; combined in the order of the workers, as `mg_reduce`
template<int K, class F> static std::array<double, K> mg_sums( SI n, F &&term ) {
    const int T = mg_threads( n );
    MgProf::count( T );
    std::vector<std::array<double, K>> part( T );
    auto slice = [&]( int t ) {
        const SI end = n * ( t + 1 ) / T;
        std::array<double, K> r{};
        for ( SI i = n * t / T; i < end; ++i ) term( i, r );
        part[ t ] = r;
    };
    if ( T == 1 ) slice( 0 ); else cpu_thread_pool().run_threads( T, slice );
    std::array<double, K> r{};
    for ( const auto &p : part ) for ( int k = 0; k < K; ++k ) r[ k ] += p[ k ];
    return r;
}
template<class F> static double mg_max( SI n, F &&term ) { return mg_reduce( n, 0.0, term, true ); }

static double mg_now() {
    using namespace std::chrono;
    return duration<double>( steady_clock::now().time_since_epoch() ).count();
}

/// an allocator whose `resize` leaves the new elements UNINITIALIZED: the arrays of the hierarchy are written in full by a
/// parallel pass right after, and zeroing them first was a sequential pass over hundreds of MB ( 3D, 1e6 unknowns )
template<class T> struct MgNoInit : std::allocator<T> {
    template<class U> struct rebind { using other = MgNoInit<U>; };
    MgNoInit() = default;
    template<class U> MgNoInit( const MgNoInit<U> & ) {}
    template<class U> void construct( U *p ) noexcept { ::new( static_cast<void *>( p ) ) U; }
    template<class U, class... A> void construct( U *p, A &&...a ) { ::new( static_cast<void *>( p ) ) U( std::forward<A>( a )... ); }
};
template<class T> using MgVec = std::vector<T, MgNoInit<T>>;

/// THE COMPACT COPY of a matrix, for the loops of the cycle: 32-bit indices and float values, 8 bytes per entry against 16.
/// At 1e6 unknowns the smoother is bound by the memory bandwidth ( measured: 8 -> 16 threads gain 1.7x, 16 -> 36 1.25x ),
/// and the matrices are most of what it reads. A preconditioner does not need the last digits; the outer CG keeps the
/// double matrix. `dia` is DOUBLE and corrected so that every row keeps its sum ( `dia - sum val` as in the double
/// matrix ): the constants stay in the kernel, which the gauge of the solve relies on. Empty ( `on` false ) when the
/// indices do not fit in 32 bits: the loops then read the double matrix.
struct MgCompact {
    bool                       on = false;
    MgVec<std::uint32_t>       row, col;
    MgVec<float>               val;
    MgVec<double>              dia;
};

/// one level. Level 0 POINTS at the caller's laplacian, the others own their matrix.
/// Convention everywhere: `y_i = dia_i x_i - sum_e val_e x_( col_e )`.
struct MgLevel {
    SI                n = 0, nnz = 0;
    const SI         *row = nullptr, *col = nullptr;
    const double     *val = nullptr, *dia = nullptr;
    MgVec<SI>           orow, ocol;                  ///< ownership, for the coarse levels
    MgVec<double>       oval, odia;
    MgCompact           cm;                          ///< what the cycle reads
    std::vector<double> rlx;                         ///< the spai0 coefficient, ONE PER ROW
    double              lmax = 2;                    ///< Gershgorin bound on `M^-1 A`
    MgVec<double>       x, r, y, z;                  ///< the cycle ( `y`, `z`: the two buffers )
    std::vector<double> b;                           ///< ( level 0's is lent by the outer CG: a swap )
    bool                pend = false;                ///< ( `Mg::fuse` ) the last step `x += y` is left to the reader: `x` is `x + y`
};

/// a rectangular sparse matrix in CSR: `P` ( fine x coarse ) or its transpose
struct MgCsr {
    MgVec<SI>           row, col;
    MgVec<double>       val;
    MgCompact           cm;                          ///< what the cycle reads ( `dia` unused )
};

/// `f( row, col, val )`: the compact copy of the matrix when there is one, the double one otherwise
template<class F> static void mg_with( const MgCompact &cm, const SI *row, const SI *col, const double *val, F &&f ) {
    if ( cm.on ) f( cm.row.data(), cm.col.data(), cm.val.data() );
    else         f( row, col, val );
}

/// `( A x )_i`, `y = dia x - sum val x`
template<class R, class C, class V, class X>
static double mg_row_product( const R *row, const C *col, const V *val, const double *dia, const X &x, SI i ) {
    double s = dia[ i ] * x[ i ];
    for ( SI e = SI( row[ i ] ); e < SI( row[ i + 1 ] ); ++e ) s -= double( val[ e ] ) * x[ SI( col[ e ] ) ];
    return s;
}

struct Mg : LinearSolver {
    bool   compact   = true;    ///< the cycle reads 32-bit / float copies of the matrices ( `MgCompact` )
    // ---- the settings
    int    nu        = 1;       ///< smoothing steps before and after, per level
    double cheb      = 10;      ///< `lmin = lmax / cheb`: the part of the spectrum left to the coarse level
    int    recycle   = 2;       ///< solutions kept for the Galerkin start ( 0: off )
    int    bottom_sweeps = 120; ///< smoothing sweeps at the bottom if there is no factorization
    int    rebuild   = 4;       ///< the hierarchy is rebuilt every `rebuild` solves
    double tol       = 1e-6;    ///< RELATIVE residual
    int    maxit     = 20000;
    int    watch     = 32;      ///< ( `row_scale` ) the true residual every that many iterations, the solve stopping at its floor ( `Linear.h::FloorWatch`; 0: never )
    // ---- the classical coarsening ( PMIS + extended+i, as BoomerAMG's HMIS + ext+i )
    double theta     = AMG_THETA;   ///< strength: `c_ij >= theta max_k c_ik` ( `AmgRules.h`, the card's too )
    int    pmax      = AMG_PMAX;    ///< entries kept per row of `P` ( 0: all; 3 against BoomerAMG's 4: a cheaper setup, measured )
    int    stop      = 200;     ///< the coarsening stops under this size ( the coarse rows are dense: the bottom factorization costs )
    bool   fused     = true;    ///< the Galerkin product row by coarse row, `A P` never stored ( it weighed hundreds of MB in 3D )
    bool   fuse      = true;    ///< FEWER LAUNCHES of the pool per CG iteration ( see `cg` ): passes merged, same arithmetic but the outer reductions
    int    agg_levels = 0;      ///< the first that many levels are coarsened aggressively ( two PMIS, multipass interpolation; `linear_solver()` sets 1 in 3D )
    int    agg_pmax  = 0;       ///< entries kept per row of an aggressive `P` ( 0: `pmax` )
    int    agg_paths = 2;       ///< two C points of an aggressive level are connected by that many strong paths of length 2 ( or one edge )

    const char *name() const override { return "in-house multigrid ( classical: PMIS, extended+i, Chebyshev )"; }

    /// `rank_of[ i ]`: the rank of seed `i` in the tree ( the order of the renumbered solve, and of the coarse numbering )
    void order( const std::vector<SI> &rank_of ) override {
        rg = rank_of;
        ord.resize( rg.size() );
        identity = true;
        for ( SI i = 0; i < SI( rg.size() ); ++i ) {
            ord[ rg[ i ] ] = i;
            identity &= rg[ i ] == i;
        }
        lev.clear();                                 // the aggregation changes: the hierarchy is void
        Uv.clear(); AUv.clear();                     // ... and so is the recycled subspace
    }

    bool solves( const Laplacian &L_in, const std::vector<double> &b_in, std::vector<double> &d_out ) override {
        const double t0 = mg_now();
        if ( ! lev.empty() && lev[ 0 ].n != L_in.n ) { Uv.clear(); AUv.clear(); }
        // a correction ( under a `floor` ) solves again the matrix of the solve it corrects: the hierarchy stays as it is
        const bool same = floor > 0 && ! lev.empty() && lev[ 0 ].n == L_in.n && src == L_in.c.data();
        const bool fresh = ! same && ( lev.empty() || lev[ 0 ].n != L_in.n || lev.size() == 1 || since >= std::max( rebuild, 1 ) );
        src = L_in.c.data();
        // THE TREE ORDER ( `renumber` ): the system is solved renumbered by rank, `b` permuted in and `d` out
        // assembled by rank by the caller ( `wants_rank`, `Laplacian::rk` ): solved as it is; by seed: a renumbered copy, unless the order
        // is the identity
        const bool by_rank = L_in.rk != nullptr;
        ren = by_rank || ( wants_rank( L_in.n ) );
        const Laplacian &L = by_rank || ! ren ? L_in : same ? lr : permuted( L_in );
        const SI *rk = by_rank ? L_in.rk : rg.data();    // seed -> rank
        const SI *sd = by_rank ? L_in.id.data() : ord.data();   // rank -> seed
        z0 = ren ? rk[ 0 ] : 0;
        if ( ren ) {
            bp.resize( L.n );
            mg_for( L.n, [&]( SI k, int ) { bp[ k ] = b_in[ sd[ k ] ]; } );
        }
        const std::vector<double> &b = ren ? bp : b_in;
        std::vector<double> &d = ren ? dp : d_out;
        // THE STOPPING NORM ( `LinearSolver::row_scale` ): each row relative to its scale, in the order of the solve
        if ( row_scale && SI( row_scale->size() ) == L.n ) {
            sc.resize( L.n );
            const std::vector<double> &rs = *row_scale;
            mg_for( L.n, [&]( SI k, int ) { const double s = rs[ ren ? sd[ k ] : k ]; sc[ k ] = s > 0 ? s : 0.0; } );
        } else
            sc.clear();
        double s0 = 0, f0 = 0, s1 = 0, f1 = 0;
        if ( MgProf::on() ) MgProf::usage( s0, f0 );
        if ( fresh ) { build( L ); since = 0; ++st.nb_hierarchies; }
        else if ( ! same ) repoint( L );
        if ( MgProf::on() ) { ( fresh ? pf.t_build : pf.t_repoint ) += mg_now() - t0; ++pf.solves; MgProf::usage( s1, f1 ); pf.sys_build += s1 - s0; pf.flt_build += f1 - f0; }
        since += ! same;
        const double t1 = mg_now();
        st.t_hierarchy += t1 - t0;
        const bool ok = cg( b, d );
        if ( ren ) {
            d_out.resize( L.n );
            mg_for( L.n, [&]( SI i, int ) { d_out[ i ] = dp[ rk[ i ] ]; } );
        }
        if ( MgProf::on() ) { double s2, f2; MgProf::usage( s2, f2 ); pf.sys_solve += s2 - s1; pf.flt_solve += f2 - f1; }
        st.t_res += mg_now() - t1;
        return ok;
    }

    /// THE TREE ORDER. The caller's laplacian comes by identifier, and for a cloud the identifiers are scattered in space: every
    /// gather of the cycle and of the setup then misses the caches ( node14, 2D 1e6, 64 threads: the same system renumbered at random
    /// is 2.3x slower, 3D 2x ). `true`: solved renumbered by the rank of the tree ( `order` ), at the price of a copy of the matrix.
    bool renumber = true;
    bool wants_rank( SI n ) const override { return renumber && ! identity && SI( rg.size() ) == n && n > 1; }
    const Laplacian &permuted( const Laplacian &L ) {
        const SI n = L.n;
        lr.n = n; lr.row.resize( n + 1 ); lr.dia.resize( n );
        mg_prefix( n, lr.row.data(), [&]( SI k ) { const SI i = ord[ k ]; return L.row[ i + 1 ] - L.row[ i ]; } );
        lr.col.resize( lr.row[ n ] ); lr.c.resize( lr.row[ n ] );
        mg_for( n, [&]( SI k, int ) {
            const SI i = ord[ k ];
            SI q = lr.row[ k ];
            for ( SI e = L.row[ i ]; e < L.row[ i + 1 ]; ++e, ++q ) { lr.col[ q ] = rg[ L.col[ e ] ]; lr.c[ q ] = L.c[ e ]; }
            lr.dia[ k ] = L.dia[ i ];
        } );
        return lr;
    }

    /// the time of the phases of the builds, for the benchmarks
    std::string profile() const {
        static const char *nm[ 13 ] = { "strength", "pmis", "number", "extI", "transpose", "-", "AP", "PtAP", "finish", "buffers",
                                        "cg_matvec", "cg_precond", "cg_vectors" };
        std::string s;
        for ( int k = 0; k < 13; ++k ) if ( prof[ k ] > 0 ) s += std::string( nm[ k ] ) + "=" + std::to_string( prof[ k ] ).substr( 0, 6 ) + " ";
        return s;
    }

    /// the hierarchy, for the benchmarks: `n:nnz` per level, then the operator complexity ( all `nnz + n` over the fine one's )
    std::string levels() const {
        std::string s;
        double all = 0;
        for ( const MgLevel &v : lev ) {
            s += std::to_string( v.n ) + ":" + std::to_string( v.nnz ) + " ";
            all += double( v.nnz + v.n );
        }
        if ( ! lev.empty() ) s += "oc=" + std::to_string( all / double( lev[ 0 ].nnz + lev[ 0 ].n ) );
        return s;
    }

    /// what `SDOT_MG_PROFILE` gathered ( see `MgProf` ), as JSON: per level `n`, `nnz`, the workers of its loops, and the time and
    /// launches of the pre-smoothing, the restriction, the prolongation, the post-smoothing ( the bottom solve on the last ); the outer CG
    struct Prof {
        static constexpr int NL = 32;
        double lt[ NL ][ 5 ] = {}; long ll[ NL ][ 5 ] = {};       ///< per level: pre, restrict, prolong, post, bottom
        double ot[ 8 ] = {};       long ol[ 8 ] = {};             ///< outer: matvec, dot pq, update + norm, cycle, center, dot rz, p, start
        double t_build = 0, t_repoint = 0;
        double sys_build = 0, flt_build = 0, sys_solve = 0, flt_solve = 0;   ///< ( `MgProf::usage` ) during the builds, during the rest
        long   solves = 0, iters = 0, cycles = 0;
    } pf;
    struct Tk { double t; long l; };
    static Tk tk() { return { mg_now(), MgProf::launches }; }
    static void tick( Tk &a, double &t, long &l ) { const Tk b = tk(); t += b.t - a.t; l += b.l - a.l; a = b; }
    std::string profile_json() const {
        std::string s = "{\"threads\": " + std::to_string( mg_nb_threads() ) + ", \"solves\": " + std::to_string( pf.solves ) + ", \"iters\": " + std::to_string( pf.iters ) + ", \"cycles\": " + std::to_string( pf.cycles )
                      + ", \"t_build\": " + std::to_string( pf.t_build ) + ", \"t_repoint\": " + std::to_string( pf.t_repoint )
                      + ", \"sys_build\": " + std::to_string( pf.sys_build ) + ", \"flt_build\": " + std::to_string( pf.flt_build )
                      + ", \"sys_solve\": " + std::to_string( pf.sys_solve ) + ", \"flt_solve\": " + std::to_string( pf.flt_solve ) + ", \"build\": \"" + profile() + "\", \"levels\": [";
        for ( size_t l = 0; l < lev.size() && l < size_t( Prof::NL ); ++l ) {
            s += std::string( l ? ", " : "" ) + "{\"n\": " + std::to_string( lev[ l ].n ) + ", \"nnz\": " + std::to_string( lev[ l ].nnz ) + ", \"T\": " + std::to_string( mg_threads( lev[ l ].n ) ) + ", \"t\": [";
            for ( int k = 0; k < 5; ++k ) s += std::string( k ? ", " : "" ) + std::to_string( pf.lt[ l ][ k ] );
            s += "], \"launches\": [";
            for ( int k = 0; k < 5; ++k ) s += std::string( k ? ", " : "" ) + std::to_string( pf.ll[ l ][ k ] );
            s += "]}";
        }
        s += "], \"outer_t\": [";
        for ( int k = 0; k < 8; ++k ) s += std::string( k ? ", " : "" ) + std::to_string( pf.ot[ k ] );
        s += "], \"outer_launches\": [";
        for ( int k = 0; k < 8; ++k ) s += std::string( k ? ", " : "" ) + std::to_string( pf.ol[ k ] );
        return s + "], \"launches\": " + std::to_string( MgProf::launches ) + ", \"serial\": " + std::to_string( MgProf::serial ) + "}";
    }
    ~Mg() override { if ( MgProf::on() && pf.solves ) std::fprintf( stderr, "MGPROF %s\n", profile_json().c_str() ); }

private:
    std::vector<SI>        ord, rg;                  ///< rank -> identifier, and its inverse
    bool                   ren = false;              ///< ( `renumber` ) this solve is by rank: level 0's index IS the rank
    bool                   identity = false;         ///< `order` gave the identity
    SI                     z0 = 0;                   ///< the row of seed 0 ( its equation is the gauge's ), the rank of seed 0 when `ren`
    const double          *src = nullptr;            ///< the caller's values of the last solve ( `same` )
    Laplacian              lr;                       ///< ( `renumber` ) the caller's laplacian by rank
    std::vector<double>    bp, dp;                   ///< ( `renumber` ) the right-hand side and the solution by rank
    std::vector<double>    sc;                       ///< ( `row_scale` ) the scales of the rows, in the solve's order
    std::vector<MgLevel>   lev;
    std::vector<MgCsr>     prol, prolt;              ///< `P` ( fine x coarse ) and `P^t`
    std::vector<double>    cr, cz, cp, cq;           ///< the outer CG
    std::vector<double>    cb, ct, db;               ///< ( `row_scale` ) the right-hand side and `A d`, for the true residual, and the best `d` ( `FloorWatch` )
    std::vector<std::vector<double>> Uv, AUv;        ///< the recycled subspace, and `A U` ( redone: `A` changes )
    int                    since = 0;                ///< solves since the last build
    double                 prof[ 13 ] = {};          ///< the time of the phases of the builds and of the CG ( `profile()` )
    // the buffers of the assemblies, kept from one call to the next
    std::vector<std::vector<double>> acc, tval;
    std::vector<std::vector<SI>>     tcol, lst;
    std::vector<std::vector<char>>   mkc, mkf;
#ifdef SDOT_EIGEN
    Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>, Eigen::Lower, Eigen::AMDOrdering<int>> bottom;
    bool            bottom_ready = false;
    Eigen::VectorXd eb, ex;
#endif

    /// the per-thread accumulators and markers. EVERY PASS LEAVES THEM AT ZERO ( it clears what it touched ): they only grow,
    /// each by its own thread ( a sequential `assign` of `T x nc` entries per pass cost more than the pass at 32 threads )
    void prepare_buffers( int T, SI nc, SI nf ) {
        const double t0 = mg_now();
        acc.resize( T ); tval.resize( T ); tcol.resize( T ); lst.resize( T );
        mkc.resize( T ); mkf.resize( T );
        auto grow = [&]( int t ) {
            if ( SI( acc[ t ].size() ) < nc ) acc[ t ].resize( nc, 0.0 );
            if ( SI( mkc[ t ].size() ) < nc ) mkc[ t ].resize( nc, 0 );
            if ( SI( mkf[ t ].size() ) < nf ) mkf[ t ].resize( nf, 0 );
            tcol[ t ].clear(); tval[ t ].clear(); lst[ t ].clear();
        };
        if ( T <= 1 ) grow( 0 ); else cpu_thread_pool().run_threads( T, grow );
        prof[ 9 ] += mg_now() - t0;
    }

    /// THE CSR WITHOUT SORT OR ATOMIC. Every thread filled its arena in the order of ITS rows: the lengths
    /// are summed and each row knows where it is.
    void assemble_csr( SI nl, const MgVec<SI> &len, const MgVec<SI> &loc, const MgVec<int> &thr,
                       MgVec<SI> &row, MgVec<SI> &col, MgVec<double> &val ) const {
        row.resize( nl + 1 );
        mg_prefix( nl, row.data(), [&]( SI i ) { return len[ i ]; } );
        col.resize( row[ nl ] );
        val.resize( row[ nl ] );
        mg_for( nl, [&]( SI i, int ) {
            const int t = thr[ i ];
            const SI  o = loc[ i ], p = row[ i ];
            for ( SI k = 0; k < len[ i ]; ++k ) { col[ p + k ] = tcol[ t ][ o + k ]; val[ p + k ] = tval[ t ][ o + k ]; }
        } );
    }

    /// the compact copy of a CSR of `nr` rows and `nc` columns ( `dia`: the diagonal of a square one, corrected to keep the
    /// sums of the rows; null for `P` ). One parallel pass.
    void compact_copy( MgCompact &cm, SI nr, SI nc, const SI *row, const SI *col, const double *val, const double *dia ) const {
        const SI nnz = row[ nr ];
        cm.on = compact && nnz < SI( 0xffffffff ) && nr < SI( 0xffffffff ) && nc < SI( 0xffffffff );
        if ( ! cm.on ) { cm.row.clear(); cm.col.clear(); cm.val.clear(); cm.dia.clear(); return; }
        cm.row.resize( nr + 1 ); cm.col.resize( nnz ); cm.val.resize( nnz );
        if ( dia ) cm.dia.resize( nr );
        cm.row[ nr ] = std::uint32_t( nnz );
        mg_for( nr, [&]( SI i, int ) {
            cm.row[ i ] = std::uint32_t( row[ i ] );
            double lost = 0;                         // what the rounding takes from the row's off-diagonals
            for ( SI e = row[ i ]; e < row[ i + 1 ]; ++e ) {
                const float f = float( val[ e ] );
                cm.col[ e ] = std::uint32_t( col[ e ] );
                cm.val[ e ] = f;
                lost += val[ e ] - double( f );
            }
            if ( dia ) cm.dia[ i ] = dia[ i ] - lost;
        } );
    }
    void compact_level( MgLevel &v ) const { compact_copy( v.cm, v.n, v.n, v.row, v.col, v.val, v.dia ); }
    /// the diagonal the cycle uses with the matrix it reads
    static const double *cycle_dia( const MgLevel &v ) { return v.cm.on ? v.cm.dia.data() : v.dia; }

    // ---------------------------------------------------------------- the hierarchy
    void repoint( const Laplacian &L ) {
        lev[ 0 ].row = L.row.data(); lev[ 0 ].col = L.col.data();
        lev[ 0 ].val = L.c.data();   lev[ 0 ].dia = L.dia.data();
        lev[ 0 ].nnz = SI( L.col.size() );
        compact_level( lev[ 0 ] );
        relax_coefficients( lev[ 0 ] );              // the values changed, so did the coefficients
    }

    /// THE RELAXATION COEFFICIENT, one per row: `m_i = A_ii / sum_j A_ij^2` ( spai0 ), and the Gershgorin bound
    /// of `M^-1 A` ( exact, one pass on the edges )
    void relax_coefficients( MgLevel &v ) const {
        const SI n = v.n;
        const double *dia = cycle_dia( v );
        v.rlx.resize( n );
        double mx = 0;
        mg_with( v.cm, v.row, v.col, v.val, [&]( const auto *row, const auto *, const auto *val ) {
            mx = mg_max( n, [&]( SI i ) {               // ( one pass: the coefficient, then its Gershgorin row )
                const double d = dia[ i ];
                double q = d * d, a = d;
                for ( SI e = SI( row[ i ] ); e < SI( row[ i + 1 ] ); ++e ) { const double c = val[ e ]; q += c * c; a += std::fabs( c ); }
                v.rlx[ i ] = q > 0 ? d / q : 0.0;
                return v.rlx[ i ] * a;
            } );
        } );
        v.lmax = mx > 0 ? mx : 2.0;
    }

    /// THE CHEBYSHEV SMOOTHER, the three-term recurrence. `deg` matrix-vector products, exactly like `deg` sweeps of
    /// Jacobi -- but a polynomial chosen to crush the high part of the spectrum. `fresh`: start from `x = 0`. `want_r`: leave
    /// the residual of the result in `r` ( for the restriction ), at no extra pass.
    ///
    /// FUSED PASSES: each loop of the multigrid is a launch of the pool, and on a few 1e5 unknowns the launches cost as
    /// much as the work ( measured: no gain from 8 to 16 threads ). One pass starts ( the residual, or `r = b` from `x = 0`,
    /// and the first direction ); then each pass `k` adds `y` to `x` and, while a product is needed, takes `A y` out of `r`
    /// and writes the next direction -- `deg + 1` passes where the plain recurrence makes `2 deg + 2`.
    void chebyshev( MgLevel &v, int deg, bool fresh, bool want_r ) const {
        mg_with( v.cm, v.row, v.col, v.val, [&]( const auto *row, const auto *col, const auto *val ) {
            chebyshev( v, deg, fresh, want_r, row, col, val, cycle_dia( v ) );
        } );
    }
    template<class R, class C, class V>
    void chebyshev( MgLevel &v, int deg, bool fresh, bool want_r, const R *row, const C *col, const V *val, const double *dia ) const {
        const SI n = v.n;
        v.pend = false;
        if ( fuse && deg == 1 && fresh == want_r ) {
            const double hi = v.lmax, lo = hi / std::max( cheb, 1.01 );
            const double th = ( hi + lo ) / 2;
            if ( fresh ) {
                // PRE-SMOOTHING in ONE pass: from `x = 0`, the direction `y = rlx b / th` is computed where it is read ( the neighbours'
                // too: two multiplications instead of a pass and a barrier ), `x = y`, and `r = b - A y` for the restriction
                mg_for( n, [&]( SI i, int ) {
                    const double yi = v.rlx[ i ] * v.b[ i ] / th;
                    double s = dia[ i ] * yi;
                    for ( SI e = SI( row[ i ] ); e < SI( row[ i + 1 ] ); ++e ) { const SI j = SI( col[ e ] ); s -= double( val[ e ] ) * ( v.rlx[ j ] * v.b[ j ] / th ); }
                    v.r[ i ] = v.b[ i ] - s;
                    v.x[ i ] = yi;
                } );
            } else {
                // POST-SMOOTHING: `y = rlx ( b - A x ) / th`, and `x += y` left to whoever reads `x` next ( the prolongation of the level
                // above, or the outer CG ): that pass is saved
                mg_for( n, [&]( SI i, int ) { v.y[ i ] = v.rlx[ i ] * ( v.b[ i ] - mg_row_product( row, col, val, dia, v.x, i ) ) / th; } );
                v.pend = true;
            }
            return;
        }
        auto product = [&]( const auto &x, SI i ) { return mg_row_product( row, col, val, dia, x, i ); };
        if ( deg <= 0 ) {
            mg_for( n, [&]( SI i, int ) {
                if ( fresh ) v.x[ i ] = 0;
                if ( want_r ) v.r[ i ] = v.b[ i ] - ( fresh ? 0.0 : product( v.x, i ) );
            } );
            return;
        }
        const double hi = v.lmax, lo = hi / std::max( cheb, 1.01 );
        const double th = ( hi + lo ) / 2, de = ( hi - lo ) / 2;
        const double si = th / de;
        double rh = 1 / si;
        mg_for( n, [&]( SI i, int ) {                // `r` and the first direction `y`
            double ri = v.b[ i ];
            if ( fresh ) v.x[ i ] = 0;
            else         ri -= product( v.x, i );
            v.r[ i ] = ri;
            v.y[ i ] = v.rlx[ i ] * ri / th;
        } );
        for ( int k = 0; k < deg; ++k ) {
            const bool next = k + 1 < deg;          // a next direction to write
            if ( ! next && ! want_r ) {
                mg_for( n, [&]( SI i, int ) { v.x[ i ] += v.y[ i ]; } );
                break;
            }
            // ONE PASS, with a double buffer: the product `A y` of row `i` reads `y` at the neighbours, so the next direction
            // cannot be written into `y`; we read `y`, update `x` and `r` in place ( each its own index ) and write the next
            // direction into `z`, then swap
            const double r2 = 1 / ( 2 * si - rh ), c1 = r2 * rh, c2 = 2 * r2 / de;
            mg_for( n, [&]( SI i, int ) {
                const double yi = v.y[ i ];
                const double ri = v.r[ i ] - product( v.y, i );
                v.x[ i ] += yi;
                v.r[ i ] = ri;
                if ( next ) v.z[ i ] = c1 * yi + c2 * v.rlx[ i ] * ri;
            } );
            if ( ! next ) break;
            v.y.swap( v.z );
            rh = r2;
        }
    }

    void build( const Laplacian &L ) {
        lev.clear(); prol.clear(); prolt.clear();

        MgLevel f;
        f.n = L.n; f.nnz = SI( L.col.size() );
        f.row = L.row.data(); f.col = L.col.data(); f.val = L.c.data(); f.dia = L.dia.data();
        lev.push_back( std::move( f ) );

        for ( int l = 0; lev[ l ].n > stop && l < 24; ++l )
            if ( ! coarsen( l ) )
                break;

        double t0 = mg_now();
        for ( size_t l = 0; l < lev.size(); ++l ) {
            MgLevel &v = lev[ l ];
            // ( allocated without zeroing and zeroed in parallel: five sequential passes per level were most of `finish`; the right-hand
            // side of level 0 is the caller's, lent by a swap )
            v.x.resize( v.n ); v.r.resize( v.n ); v.y.resize( v.n ); v.z.resize( v.n );
            if ( l > 0 ) v.b.resize( v.n );
            mg_for( v.n, [&]( SI i, int ) { v.x[ i ] = 0; v.r[ i ] = 0; v.y[ i ] = 0; v.z[ i ] = 0; if ( l > 0 ) v.b[ i ] = 0; } );
            if ( l == 0 || l + 1 == lev.size() ) compact_level( v );   // ( the others were compacted by `coarsen` )
            relax_coefficients( v );
        }
        factorize_bottom();
        prof[ 8 ] += mg_now() - t0;
    }

    /// level `l` -> level `l + 1`: the C points, `P`, `P^t` and `A_c = P^t A P`
    bool coarsen( int l ) {
        const SI nf = lev[ l ].n;
        prol.emplace_back();
        prolt.emplace_back();
        const SI nc = classical_prolongation( l );
        // a coarsening that stalls ( a level of isolated points ) ends the hierarchy there
        if ( ! ( nc >= 1 && double( nc ) < 0.9 * double( nf ) ) ) {
            prol.pop_back(); prolt.pop_back();
            return false;
        }
        galerkin( l, nc );
        // WHAT THE CYCLE WILL READ IS COMPACTED AT ONCE, and the doubles freed: level `l` ( the caller's at 0 ) and `P`, `P^t` are not
        // read again by the coarsening, and keeping them to the end of the build set the peak of the memory
        if ( l >= 1 ) {
            MgLevel &v = lev[ l ];
            compact_level( v );
            if ( v.cm.on ) { drop( v.orow ); drop( v.ocol ); drop( v.oval ); v.row = v.col = nullptr; v.val = nullptr; }
        }
        for ( MgCsr *m : { &prol[ l ], &prolt[ l ] } ) {
            const bool down = m == &prol[ l ];
            compact_copy( m->cm, down ? lev[ l ].n : nc, down ? nc : lev[ l ].n, m->row.data(), m->col.data(), m->val.data(), nullptr );
            if ( m->cm.on ) { drop( m->row ); drop( m->col ); drop( m->val ); }
        }
        return true;
    }
    template<class V> static void drop( V &v ) { V().swap( v ); }

    /// a number in `[ 0, 1 )` drawn from `x` ( splitmix64 ): the tie-breaker of PMIS, the same for any number of threads
    static double unit_hash( std::uint64_t x ) { return amg_unit_hash( x ); }

    /// THE CLASSICAL COARSENING: C points chosen by PMIS on the strong graph, `P` by the extended+i
    /// interpolation, truncated to `pmax` entries per row ( see the header ). `P` and `P^t` go to `prol.back()`,
    /// `prolt.back()`; returns the number of C points.
    SI classical_prolongation( int l ) {
        const MgLevel &g = lev[ l ];
        const SI nf = g.n;
        const int T = mg_nb_threads();
        const bool by_rank = l == 0 && SI( rg.size() ) == nf && ! ren;   // ( renumbered: the index is the rank )
        MgCsr &P = prol.back(), &Pt = prolt.back();

        // ---- STRENGTH. `j` strongly influences `i` when `c_ij >= theta max_k c_ik` ( the off-diagonals of a laplacian are
        //      `-c`; a positive one, possible on a coarse level, is never strong ). The matrix is symmetric, so "`i` strongly
        //      influences `j`" reads `c_ij` against the maximum of row `j`: no transposed graph.
        const double ts = mg_now();
        MgVec<double> rmax( nf ), w( nf );               // ( no zeroing: written in full by the passes below )
        mg_for( nf, [&]( SI i, int ) {
            double m = 0;
            for ( SI e = g.row[ i ]; e < g.row[ i + 1 ]; ++e ) m = std::max( m, g.val[ e ] );
            rmax[ i ] = theta * m;
        } );
        MgVec<char> S( g.nnz );                          // `S[ e ]`: `col[ e ]` in `S_i`
        mg_for( nf, [&]( SI i, int ) {
            SI lam = 0;                                  // `| S_i^t |`, the points `i` influences
            for ( SI e = g.row[ i ]; e < g.row[ i + 1 ]; ++e ) {
                const double c = g.val[ e ];
                S[ e ] = c > 0 && c >= rmax[ i ];
                lam += c > 0 && c >= rmax[ g.col[ e ] ];
            }
            w[ i ] = double( lam ) + unit_hash( std::uint64_t( by_rank ? rg[ i ] : i ) );
        } );
        auto strong_in = [&]( SI e ) { const double c = g.val[ e ]; return c > 0 && c >= rmax[ g.col[ e ] ]; };
        prof[ 0 ] += mg_now() - ts;
        double t0 = mg_now();
        auto tick = [&]( int k ) { const double t1 = mg_now(); prof[ k ] += t1 - t0; t0 = t1; };

        // ---- PMIS. An undecided point whose measure beats every undecided point it is strongly connected to ( either
        //      way ) becomes C; an undecided point that strongly depends on a new C becomes F. Two passes per round,
        //      each writing only its own row: deterministic. Every F point has a strong C neighbour.
        MgVec<char> st( nf ), fl( nf );                  // 0 undecided, 1 C, 2 F; `fl`: a C of this round
        mg_for( nf, [&]( SI i, int ) { st[ i ] = 0; fl[ i ] = 0; } );
        for ( int round = 0; round < 1000; ++round ) {
            const double und = mg_sum( nf, [&]( SI i ) {
                if ( st[ i ] ) { fl[ i ] = 0; return 0.0; }
                bool top = true;
                for ( SI e = g.row[ i ]; e < g.row[ i + 1 ] && top; ++e ) {
                    const SI j = g.col[ e ];
                    if ( st[ j ] || ! ( S[ e ] || strong_in( e ) ) ) continue;
                    top = w[ j ] < w[ i ] || ( w[ j ] == w[ i ] && j < i );
                }
                fl[ i ] = top;
                return 1.0;
            } );
            if ( und == 0 ) break;
            mg_for( nf, [&]( SI i, int ) {
                if ( st[ i ] ) return;
                if ( fl[ i ] ) { st[ i ] = 1; return; }
                for ( SI e = g.row[ i ]; e < g.row[ i + 1 ]; ++e )
                    if ( S[ e ] && fl[ g.col[ e ] ] ) { st[ i ] = 2; return; }
            } );
        }

        const bool aggressive = l < agg_levels;
        if ( aggressive )
            second_pmis( g, S, strong_in, by_rank, st );
        tick( 1 );
        // ---- the coarse numbering, in the order of the tree at level 0 ( the coarse levels keep the locality )
        // ( in parallel: the C points counted per slice of ranks, then numbered from the slice's offset; `ci` -1 elsewhere )
        MgVec<SI> ci( nf );
        const SI nc = mg_number( nf, [&]( SI k ) { return by_rank ? ord[ k ] : k; }, [&]( SI i ) { return st[ i ] == 1; }, ci );
        tick( 2 );
        if ( ! ( nc >= 1 && double( nc ) < 0.9 * double( nf ) ) )
            return nc;

        if ( aggressive ) {
            multipass( g, S, st, ci, nc, P );
            tick( 3 );
            transpose( P, nf, nc, Pt );
            tick( 4 );
            return nc;
        }

        // ---- EXTENDED+I. For an F point `i`, `C^_i` = its strong C neighbours and those of its strong F neighbours. With
        //      `a = -c` the matrix entries and `a-` their negative part:
        //          w_ik = -( a_ik + sum_{ j in F_i^s } a_ij a-_jk / D_j ) / a~_ii,    D_j = a-_ji + sum_{ l in C^_i } a-_jl
        //          a~_ii = a_ii + sum_{ n weak, not in C^_i } a_in + sum_{ j in F_i^s } a_ij a-_ji / D_j
        //      On a zero row sum the weights sum to one; they are RESCALED to sum exactly to one after the truncation to the
        //      `pmax` largest, which keeps the constants in the range of `P` ( the gauge of the solve relies on it ).
        prepare_buffers( T, nc, 0 );
        MgVec<SI> len( nf ), loc( nf );
        MgVec<int> thr( nf );
        std::vector<std::vector<std::pair<double,SI>>> big( T );
        mg_for( nf, [&]( SI i, int t ) {
            std::vector<SI> &tc = tcol[ t ];
            loc[ i ] = SI( tc.size() ); thr[ i ] = t;
            if ( st[ i ] == 1 ) { tc.push_back( ci[ i ] ); tval[ t ].push_back( 1.0 ); len[ i ] = 1; return; }
            len[ i ] = ext_i_row( g, S, st, ci, i, t, pmax, big[ t ] );
        } );
        assemble_csr( nf, len, loc, thr, P.row, P.col, P.val );
        tick( 3 );
        transpose( P, nf, nc, Pt );
        tick( 4 );
        return nc;
    }

    /// THE EXTENDED+I ROW of the F point `i` onto the points `st == 1` ( `ci`: their coarse numbers ), the `kmax` largest weights
    /// kept and rescaled to sum to one, pushed on the arenas of thread `t`; returns its length
    SI ext_i_row( const MgLevel &g, const MgVec<char> &S, const MgVec<char> &st, const MgVec<SI> &ci, SI i, int t, SI kmax,
                  std::vector<std::pair<double,SI>> &bg ) {
            std::vector<double> &ac = acc[ t ];
            std::vector<char> &mk = mkc[ t ];
            std::vector<SI> &tc = tcol[ t ];
            std::vector<double> &tv = tval[ t ];
            const SI beg = SI( tc.size() );
            // `C^_i` and the numerators of the weights ( the rule: `AmgRules.h::amg_ext_i`, the card's too ), in the dense
            // accumulators of the thread
            struct Gr {
                const MgLevel &g; const MgVec<char> &S, &st; const MgVec<SI> &ci;
                SI beg( SI i ) const { return g.row[ i ]; }
                SI end( SI i ) const { return g.row[ i + 1 ]; }
                SI col( SI e ) const { return g.col[ e ]; }
                double c( SI e ) const { return g.val[ e ]; }
                double dia( SI i ) const { return g.dia[ i ]; }
                bool strong( SI, SI e ) const { return S[ e ]; }
                bool is_c( SI j ) const { return st[ j ] == 1; }
                SI coarse( SI j ) const { return ci[ j ]; }
            } gr{ g, S, st, ci };
            struct Hat {
                std::vector<double> &ac; std::vector<char> &mk; std::vector<SI> &tc;
                void add( SI a ) { if ( ! mk[ a ] ) { mk[ a ] = 1; tc.push_back( a ); } }
                bool has( SI a ) const { return mk[ a ]; }
                void acc( SI a, double v ) { ac[ a ] += v; }
            } hat{ ac, mk, tc };
            const double dg = amg_ext_i( gr, i, hat );
            // the weights `-ac / dg`, the largest `pmax` kept, rescaled to sum to one
            bg.clear();
            for ( SI k = beg; k < SI( tc.size() ); ++k ) {
                const SI a = tc[ k ];
                const double v = dg != 0 ? -ac[ a ] / dg : 0.0;
                ac[ a ] = 0; mk[ a ] = 0;
                if ( v != 0 ) bg.emplace_back( v, a );
            }
            tc.resize( beg );
            if ( kmax > 0 && SI( bg.size() ) > kmax ) {
                std::nth_element( bg.begin(), bg.begin() + kmax, bg.end(), []( const auto &x, const auto &y ) {
                    return std::fabs( x.first ) > std::fabs( y.first ) || ( std::fabs( x.first ) == std::fabs( y.first ) && x.second < y.second ); } );
                bg.resize( kmax );
            }
            double sum = 0;
            for ( const auto &p : bg ) sum += p.first;
            if ( ! ( sum > 0 ) ) {                       // degenerate ( none on a laplacian ): the C neighbours, weighted by `c`
                bg.clear(); sum = 0;
                for ( SI e = g.row[ i ]; e < g.row[ i + 1 ]; ++e )
                    if ( st[ g.col[ e ] ] == 1 && g.val[ e ] > 0 ) { bg.emplace_back( g.val[ e ], ci[ g.col[ e ] ] ); sum += g.val[ e ]; }
            }
            for ( const auto &p : bg ) { tc.push_back( p.second ); tv.push_back( p.first / sum ); }
            return SI( bg.size() );
    }

    /// AGGRESSIVE COARSENING, second stage ( BoomerAMG's `agg_nl` ): PMIS again, among the C points of the first one, on the graph
    /// of the strong paths of length one or two ( through any point, either direction ). The C points it rejects become F: the
    /// coarse level is about a third of what one PMIS gives, and the F points are up to three edges from a C point ( `multipass`
    /// interpolates them ).
    template<class In>
    void second_pmis( const MgLevel &g, const MgVec<char> &S, const In &strong_in, bool by_rank, MgVec<char> &st ) {
        const SI nf = g.n;
        const int T = mg_nb_threads();
        std::vector<SI> c1, pos( nf, -1 );
        for ( SI i = 0; i < nf; ++i ) if ( st[ i ] == 1 ) { pos[ i ] = SI( c1.size() ); c1.push_back( i ); }
        const SI m = SI( c1.size() );
        // the graph, as a CSR over the indices of `c1`
        prepare_buffers( T, 0, nf );
        MgVec<SI> len( m ), loc( m );
        MgVec<int> thr( m );
        auto strong = [&]( SI e ) { return S[ e ] || strong_in( e ); };
        mg_for( m, [&]( SI k, int t ) {
            std::vector<char> &mk = mkf[ t ];
            std::vector<SI> &tc = tcol[ t ];
            const SI beg = SI( tc.size() ), i = c1[ k ];
            // `mk[ q ] - 1`: the strong paths from `i` to `q` found ( a direct one counts as `agg_paths` ), saturated
            mk[ i ] = 100;
            auto add = [&]( SI q, int w ) {
                if ( st[ q ] != 1 || mk[ q ] >= 100 ) return;
                if ( ! mk[ q ] ) { mk[ q ] = 1; tc.push_back( q ); }
                mk[ q ] = char( std::min( int( mk[ q ] ) + w, 99 ) );
            };
            for ( SI e = g.row[ i ]; e < g.row[ i + 1 ]; ++e ) {
                if ( ! strong( e ) ) continue;
                const SI j = g.col[ e ];
                add( j, agg_paths );
                for ( SI f = g.row[ j ]; f < g.row[ j + 1 ]; ++f ) if ( strong( f ) ) add( g.col[ f ], 1 );
            }
            mk[ i ] = 0;
            SI kept = beg;
            for ( SI q = beg; q < SI( tc.size() ); ++q ) {
                const SI r = tc[ q ];
                if ( mk[ r ] - 1 >= agg_paths ) tc[ kept++ ] = pos[ r ];
                mk[ r ] = 0;
            }
            tc.resize( kept );
            loc[ k ] = beg; len[ k ] = SI( tc.size() ) - beg; thr[ k ] = t;
        } );
        MgVec<SI> row( m + 1 ), col;
        row[ 0 ] = 0;
        for ( SI k = 0; k < m; ++k ) row[ k + 1 ] = row[ k ] + len[ k ];
        col.resize( row[ m ] );
        mg_for( m, [&]( SI k, int ) { for ( SI q = 0; q < len[ k ]; ++q ) col[ row[ k ] + q ] = tcol[ thr[ k ] ][ loc[ k ] + q ]; } );
        // PMIS on it ( a symmetric graph: the measure is the degree )
        std::vector<double> w( m );
        mg_for( m, [&]( SI k, int ) { w[ k ] = double( row[ k + 1 ] - row[ k ] ) + unit_hash( std::uint64_t( by_rank ? rg[ c1[ k ] ] : c1[ k ] ) + 0x5bd1e995ull ); } );
        std::vector<char> s2( m, 0 ), fl( m, 0 );
        for ( int round = 0; round < 1000; ++round ) {
            const double und = mg_sum( m, [&]( SI k ) {
                if ( s2[ k ] ) { fl[ k ] = 0; return 0.0; }
                bool top = true;
                for ( SI e = row[ k ]; e < row[ k + 1 ] && top; ++e ) {
                    const SI q = col[ e ];
                    if ( ! s2[ q ] ) top = w[ q ] < w[ k ] || ( w[ q ] == w[ k ] && q < k );
                }
                fl[ k ] = top;
                return 1.0;
            } );
            if ( und == 0 ) break;
            mg_for( m, [&]( SI k, int ) {
                if ( s2[ k ] ) return;
                if ( fl[ k ] ) { s2[ k ] = 1; return; }
                for ( SI e = row[ k ]; e < row[ k + 1 ]; ++e ) if ( fl[ col[ e ] ] ) { s2[ k ] = 2; return; }
            } );
        }
        mg_for( m, [&]( SI k, int ) { st[ c1[ k ] ] = s2[ k ]; } );
    }

    /// MULTIPASS INTERPOLATION, for the aggressive levels: pass `p` interpolates the points that have strong neighbours
    /// interpolated by the passes before ( the C points are pass 0 ), from those neighbours, `P_i = sum_j c_ij P_j / sum_j c_ij`;
    /// truncated to `agg_pmax` and rescaled to sum to one. A pass that finds nobody is redone with the weak neighbours too ( a
    /// connected graph is then always covered ). Each pass reads only the rows of the passes before: deterministic.
    void multipass( const MgLevel &g, const MgVec<char> &S, const MgVec<char> &st, const MgVec<SI> &ci, SI nc, MgCsr &P ) {
        const SI nf = g.n;
        const int T = mg_nb_threads();
        constexpr int UNDONE = 1 << 30;
        std::vector<int> ps( nf, UNDONE );               // the pass that interpolated the point
        MgVec<SI> goff( nf ), glen( nf ), Gc;            // the rows found so far
        MgVec<double> Gv;
        SI cur = 0;
        for ( SI i = 0; i < nf; ++i ) if ( st[ i ] == 1 ) { goff[ i ] = cur++; glen[ i ] = 1; ps[ i ] = 0; }
        Gc.resize( cur ); Gv.resize( cur );
        mg_for( nf, [&]( SI i, int ) { if ( st[ i ] == 1 ) { Gc[ goff[ i ] ] = ci[ i ]; Gv[ goff[ i ] ] = 1.0; } } );
        MgVec<SI> len( nf ), loc( nf );
        MgVec<int> thr( nf );
        std::vector<char> pn( nf, 0 );
        std::vector<std::vector<std::pair<double,SI>>> big( T );
        const SI kmax = agg_pmax > 0 ? agg_pmax : pmax;
        bool weak = false;
        SI left = nf - cur;
        for ( int p = 1; left > 0 && p < 1000; ++p ) {
            prepare_buffers( T, nc, 0 );
            const bool wk = weak;
            mg_for( nf, [&]( SI i, int t ) {
                pn[ i ] = 0;
                if ( ps[ i ] != UNDONE ) return;
                double sc = 0;
                for ( SI e = g.row[ i ]; e < g.row[ i + 1 ]; ++e )
                    if ( ( wk || S[ e ] ) && ps[ g.col[ e ] ] < p && g.val[ e ] > 0 ) sc += g.val[ e ];
                if ( ! ( sc > 0 ) ) return;
                std::vector<double> &ac = acc[ t ];
                std::vector<char> &mk = mkc[ t ];
                std::vector<SI> &tc = tcol[ t ];
                std::vector<double> &tv = tval[ t ];
                const SI beg = SI( tc.size() );
                for ( SI e = g.row[ i ]; e < g.row[ i + 1 ]; ++e ) {
                    const SI j = g.col[ e ];
                    if ( ! ( ( wk || S[ e ] ) && ps[ j ] < p && g.val[ e ] > 0 ) ) continue;
                    const double f = g.val[ e ] / sc;
                    for ( SI q = goff[ j ]; q < goff[ j ] + glen[ j ]; ++q ) {
                        const SI a = Gc[ q ];
                        if ( ! mk[ a ] ) { mk[ a ] = 1; tc.push_back( a ); }
                        ac[ a ] += f * Gv[ q ];
                    }
                }
                std::vector<std::pair<double,SI>> &bg = big[ t ];
                bg.clear();
                for ( SI q = beg; q < SI( tc.size() ); ++q ) { const SI a = tc[ q ]; bg.emplace_back( ac[ a ], a ); ac[ a ] = 0; mk[ a ] = 0; }
                tc.resize( beg );
                if ( kmax > 0 && SI( bg.size() ) > kmax ) {
                    std::nth_element( bg.begin(), bg.begin() + kmax, bg.end(), []( const auto &x, const auto &y ) {
                        return x.first > y.first || ( x.first == y.first && x.second < y.second ); } );
                    bg.resize( kmax );
                }
                double sum = 0;
                for ( const auto &q : bg ) sum += q.first;
                for ( const auto &q : bg ) { tc.push_back( q.second ); tv.push_back( q.first / sum ); }
                loc[ i ] = beg; len[ i ] = SI( bg.size() ); thr[ i ] = t; pn[ i ] = 1;
            } );
            // the rows of this pass join the store
            const SI start = cur;
            for ( SI i = 0; i < nf; ++i ) if ( pn[ i ] ) { goff[ i ] = cur; glen[ i ] = len[ i ]; cur += len[ i ]; }
            if ( cur == start && SI( std::count( pn.begin(), pn.end(), 1 ) ) == 0 ) {
                if ( weak ) break;                       // nothing reachable is left ( a disconnected point: no row )
                weak = true;
                continue;
            }
            weak = false;
            Gc.resize( cur ); Gv.resize( cur );
            const double got = mg_sum( nf, [&]( SI i ) {
                if ( ! pn[ i ] ) return 0.0;
                for ( SI q = 0; q < len[ i ]; ++q ) { Gc[ goff[ i ] + q ] = tcol[ thr[ i ] ][ loc[ i ] + q ]; Gv[ goff[ i ] + q ] = tval[ thr[ i ] ][ loc[ i ] + q ]; }
                ps[ i ] = p;
                return 1.0;
            } );
            left -= SI( got );
        }
        // `P`, in the order of the rows
        P.row.resize( nf + 1 );
        P.row[ 0 ] = 0;
        for ( SI i = 0; i < nf; ++i ) P.row[ i + 1 ] = P.row[ i ] + ( ps[ i ] == UNDONE ? 0 : glen[ i ] );
        P.col.resize( P.row[ nf ] ); P.val.resize( P.row[ nf ] );
        mg_for( nf, [&]( SI i, int ) {
            for ( SI q = 0; q < P.row[ i + 1 ] - P.row[ i ]; ++q ) { P.col[ P.row[ i ] + q ] = Gc[ goff[ i ] + q ]; P.val[ P.row[ i ] + q ] = Gv[ goff[ i ] + q ]; }
        } );
    }

    /// `Pt = P^t`, `P` having `nr` rows and `nc` columns: counted and placed with atomics, then every row sorted ( the
    /// result does not depend on the threads )
    static void transpose( const MgCsr &P, SI nr, SI nc, MgCsr &Pt ) {
        std::vector<std::atomic<SI>> cnt( nc );
        mg_for( nr, [&]( SI i, int ) {
            for ( SI e = P.row[ i ]; e < P.row[ i + 1 ]; ++e ) cnt[ P.col[ e ] ].fetch_add( 1, std::memory_order_relaxed );
        } );
        Pt.row.resize( nc + 1 );
        mg_prefix( nc, Pt.row.data(), [&]( SI a ) { return cnt[ a ].load( std::memory_order_relaxed ); } );
        mg_for( nc, [&]( SI a, int ) { cnt[ a ].store( Pt.row[ a ], std::memory_order_relaxed ); } );
        Pt.col.resize( Pt.row[ nc ] );
        Pt.val.resize( Pt.row[ nc ] );
        mg_for( nr, [&]( SI i, int ) {
            for ( SI e = P.row[ i ]; e < P.row[ i + 1 ]; ++e ) {
                const SI k = cnt[ P.col[ e ] ].fetch_add( 1, std::memory_order_relaxed );
                Pt.col[ k ] = i; Pt.val[ k ] = P.val[ e ];
            }
        } );
        mg_for( nc, [&]( SI a, int ) {                   // insertion sort: the rows hold a few tens of entries
            for ( SI k = Pt.row[ a ] + 1; k < Pt.row[ a + 1 ]; ++k ) {
                const SI c = Pt.col[ k ]; const double v = Pt.val[ k ];
                SI q = k;
                for ( ; q > Pt.row[ a ] && Pt.col[ q - 1 ] > c; --q ) { Pt.col[ q ] = Pt.col[ q - 1 ]; Pt.val[ q ] = Pt.val[ q - 1 ]; }
                Pt.col[ q ] = c; Pt.val[ q ] = v;
            }
        } );
    }

    /// THE GALERKIN PRODUCT `A_c = P^t A P`: `AP = A P` ( one fine row per thread ), then `P^t ( AP )`
    void galerkin( int l, SI nc ) {
        const MgLevel &g = lev[ l ];
        const SI nf = g.n;
        const int T = mg_nb_threads();
        const MgCsr &P = prol[ l ], &Pt = prolt[ l ];

        double t0 = mg_now();
        // ---- 3. `AP = A P`, one fine row per thread ( not when `fused`: step 4 recomputes the rows of `AP` it needs )
        MgCsr AP;
        if ( ! fused ) {
            prepare_buffers( T, nc, 0 );
            MgVec<SI> len( nf ), loc( nf );
            MgVec<int> thr( nf );
            mg_for( nf, [&]( SI i, int t ) {
                                std::vector<double> &ac = acc[ t ];
                std::vector<char> &mk = mkc[ t ];
                std::vector<SI> &tc = tcol[ t ];
                std::vector<double> &tv = tval[ t ];
                const SI beg = SI( tc.size() );
                for ( SI e = P.row[ i ]; e < P.row[ i + 1 ]; ++e ) {    // `dia_i P[ i ][ . ]`
                    const SI b = P.col[ e ];
                    if ( ! mk[ b ] ) { mk[ b ] = 1; tc.push_back( b ); }
                    ac[ b ] += g.dia[ i ] * P.val[ e ];
                }
                for ( SI e = g.row[ i ]; e < g.row[ i + 1 ]; ++e ) {    // `- sum_j c_ij P[ j ][ . ]`
                    const SI j = g.col[ e ];
                    const double c = g.val[ e ];
                    for ( SI f = P.row[ j ]; f < P.row[ j + 1 ]; ++f ) {
                        const SI b = P.col[ f ];
                        if ( ! mk[ b ] ) { mk[ b ] = 1; tc.push_back( b ); }
                        ac[ b ] -= c * P.val[ f ];
                    }
                }
                for ( SI k = beg; k < SI( tc.size() ); ++k ) {
                    tv.push_back( ac[ tc[ k ] ] );
                    ac[ tc[ k ] ] = 0; mk[ tc[ k ] ] = 0;
                }
                loc[ i ] = beg; len[ i ] = SI( tc.size() ) - beg; thr[ i ] = t;
            } );
            assemble_csr( nf, len, loc, thr, AP.row, AP.col, AP.val );
        }

        { const double t1 = mg_now(); prof[ 6 ] += t1 - t0; t0 = t1; }
        // ---- 4. `A_c = P^t ( AP )`, one COARSE row per thread
        MgLevel c;
        c.n = nc;
        {
            prepare_buffers( T, nc, 0 );
            MgVec<SI> len( nc ), loc( nc );
            MgVec<int> thr( nc );
            MgVec<double> dia( nc );                     // ( written for every coarse row: each has its diagonal )
            mg_for( nc, [&]( SI a, int t ) {
                                std::vector<double> &ac = acc[ t ];
                std::vector<char> &mk = mkc[ t ];
                std::vector<SI> &tc = tcol[ t ];
                std::vector<double> &tv = tval[ t ];
                const SI beg = SI( tc.size() );
                auto add = [&]( SI b, double v ) { if ( ! mk[ b ] ) { mk[ b ] = 1; tc.push_back( b ); } ac[ b ] += v; };
                for ( SI k = Pt.row[ a ]; k < Pt.row[ a + 1 ]; ++k ) {
                    const SI i = Pt.col[ k ];
                    const double w = Pt.val[ k ];
                    if ( ! fused ) {
                        for ( SI f = AP.row[ i ]; f < AP.row[ i + 1 ]; ++f ) add( AP.col[ f ], w * AP.val[ f ] );
                        continue;
                    }
                    // `w ( A P )_i`, row `i` of `A P` computed here: `dia_i P_i - sum_j c_ij P_j`
                    const double wd = w * g.dia[ i ];
                    for ( SI f = P.row[ i ]; f < P.row[ i + 1 ]; ++f ) add( P.col[ f ], wd * P.val[ f ] );
                    for ( SI e = g.row[ i ]; e < g.row[ i + 1 ]; ++e ) {
                        const SI j = g.col[ e ];
                        const double q = -w * g.val[ e ];
                        for ( SI f = P.row[ j ]; f < P.row[ j + 1 ]; ++f ) add( P.col[ f ], q * P.val[ f ] );
                    }
                }
                // THE DIAGONAL LEAVES THE LIST and the off-diagonals change sign: the convention is
                // `y = dia x - sum val x`, so `val_ab = - A_c[ a ][ b ]`
                SI kept = beg;
                for ( SI k = beg; k < SI( tc.size() ); ++k ) {
                    const SI b = tc[ k ];
                    const double v = ac[ b ];
                    ac[ b ] = 0; mk[ b ] = 0;
                    if ( b == a ) { dia[ a ] = v; continue; }
                    tc[ kept ] = b; tv.push_back( -v ); ++kept;
                }
                tc.resize( kept );
                loc[ a ] = beg; len[ a ] = kept - beg; thr[ a ] = t;
            } );
            assemble_csr( nc, len, loc, thr, c.orow, c.ocol, c.oval );
            c.nnz = c.orow[ nc ];
            c.odia.resize( nc );
            mg_for( nc, [&]( SI a, int ) { c.odia[ a ] = dia[ a ] > 0 ? dia[ a ] : 1.0; } );
        }
        prof[ 7 ] += mg_now() - t0;
        lev.push_back( std::move( c ) );
        MgLevel &v = lev.back();                      // after the move: the buffers have moved
        v.row = v.orow.data(); v.col = v.ocol.data(); v.val = v.oval.data(); v.dia = v.odia.data();
    }

    /// the coarsest level, factorized ONCE per hierarchy; the gauge is `x[ 0 ] = 0` there ( row and column
    /// struck out ): the coarse laplacian is singular, and that suffices
    void factorize_bottom() {
#ifdef SDOT_EIGEN
        bottom_ready = false;
        const MgLevel &g = lev.back();
        const SI m = g.n - 1;
        if ( m <= 0 )
            return;
        std::vector<Eigen::Triplet<double>> tr;
        tr.reserve( size_t( g.nnz + m ) );
        for ( SI i = 1; i < g.n; ++i ) {
            tr.emplace_back( int( i - 1 ), int( i - 1 ), g.dia[ i ] );
            for ( SI e = g.row[ i ]; e < g.row[ i + 1 ]; ++e )
                if ( g.col[ e ] >= 1 )
                    tr.emplace_back( int( i - 1 ), int( g.col[ e ] - 1 ), -g.val[ e ] );
        }
        Eigen::SparseMatrix<double> A( m, m );
        A.setFromTriplets( tr.begin(), tr.end() );
        bottom.compute( A );
        bottom_ready = bottom.info() == Eigen::Success;
        eb.resize( m ); ex.resize( m );
#endif
    }

    // ---------------------------------------------------------------- the blocks
    static void matvec( const MgLevel &v, const std::vector<double> &x, std::vector<double> &y ) {
        const SI n = v.n;
        mg_for( n, [&]( SI i, int t ) {
            double s = v.dia[ i ] * x[ i ];
            for ( SI e = v.row[ i ]; e < v.row[ i + 1 ]; ++e ) s -= v.val[ e ] * x[ v.col[ e ] ];
            y[ i ] = s;
        } );
    }
    static double dot( const std::vector<double> &u, const std::vector<double> &v ) {
        const SI n = SI( u.size() );
        return mg_sum( n, [&]( SI i ) { return u[ i ] * v[ i ]; } );
    }

    // ---------------------------------------------------------------- the V-cycle
    void cycle( int l ) {
        MgLevel &g = lev[ l ];
        const bool PF = MgProf::on() && l < Prof::NL;
        Tk a = PF ? tk() : Tk{};
        if ( PF && l == 0 ) ++pf.cycles;
        if ( l + 1 == int( lev.size() ) ) {
            struct Bot { Mg &m; int l; bool PF; Tk &a; ~Bot() { if ( PF ) tick( a, m.pf.lt[ l ][ 4 ], m.pf.ll[ l ][ 4 ] ); } } bot{ *this, l, PF, a };
#ifdef SDOT_EIGEN
            if ( bottom_ready ) {
                for ( SI i = 1; i < g.n; ++i ) eb[ i - 1 ] = g.b[ i ];
                ex = bottom.solve( eb );
                g.x[ 0 ] = 0;
                for ( SI i = 1; i < g.n; ++i ) g.x[ i ] = ex[ i - 1 ];
                return;
            }
#endif
            chebyshev( g, bottom_sweeps, true, false );
            return;
        }
        MgLevel &c = lev[ l + 1 ];
        const SI nf = g.n, ncc = c.n;

        chebyshev( g, nu, true, true );              // the residual comes with it
        if ( PF ) tick( a, pf.lt[ l ][ 0 ], pf.ll[ l ][ 0 ] );
        // THE RESTRICTION IS A GATHER, never a scatter: no atomic. `P^t` is a CSR product.
        const MgCsr &Pt = prolt[ l ];
        mg_with( Pt.cm, Pt.row.data(), Pt.col.data(), Pt.val.data(), [&]( const auto *row, const auto *col, const auto *val ) {
            mg_for( ncc, [&]( SI a, int ) {
                double s = 0;
                for ( SI k = SI( row[ a ] ); k < SI( row[ a + 1 ] ); ++k ) s += double( val[ k ] ) * g.r[ SI( col[ k ] ) ];
                c.b[ a ] = s;
            } );
        } );
        if ( PF ) tick( a, pf.lt[ l ][ 1 ], pf.ll[ l ][ 1 ] );
        cycle( l + 1 );
        if ( PF ) a = tk();
        const MgCsr &P = prol[ l ];
        mg_with( P.cm, P.row.data(), P.col.data(), P.val.data(), [&]( const auto *row, const auto *col, const auto *val ) {
            mg_for( nf, [&]( SI i, int ) {
                double s = 0;
                if ( c.pend ) for ( SI e = SI( row[ i ] ); e < SI( row[ i + 1 ] ); ++e ) { const SI j = SI( col[ e ] ); s += double( val[ e ] ) * ( c.x[ j ] + c.y[ j ] ); }
                else          for ( SI e = SI( row[ i ] ); e < SI( row[ i + 1 ] ); ++e ) s += double( val[ e ] ) * c.x[ SI( col[ e ] ) ];
                g.x[ i ] += s;
            } );
        } );
        if ( PF ) tick( a, pf.lt[ l ][ 2 ], pf.ll[ l ][ 2 ] );
        chebyshev( g, nu, false, false );
        if ( PF ) tick( a, pf.lt[ l ][ 3 ], pf.ll[ l ][ 3 ] );
    }

    /// the small dense system `G y = f`, `G` symmetric positive definite, `k <= 32`. Hand-written Cholesky with a
    /// safety ridge: two successive solutions can be nearly collinear and `G` singular -- we decline rather than return
    /// anything, the start being only a bonus.
    static bool solve_dense( std::vector<double> &G, std::vector<double> &f, int k ) {
        double tr = 0;
        for ( int j = 0; j < k; ++j ) tr += G[ size_t( j ) * k + j ];
        if ( ! ( tr > 0 ) ) return false;
        const double eps = tr / double( k ) * 1e-12;
        for ( int j = 0; j < k; ++j ) G[ size_t( j ) * k + j ] += eps;
        for ( int j = 0; j < k; ++j ) {                  // Cholesky in place, lower triangle
            double s = G[ size_t( j ) * k + j ];
            for ( int q = 0; q < j; ++q ) s -= G[ size_t( j ) * k + q ] * G[ size_t( j ) * k + q ];
            if ( ! ( s > 0 ) ) return false;
            const double dj = std::sqrt( s );
            G[ size_t( j ) * k + j ] = dj;
            for ( int i = j + 1; i < k; ++i ) {
                double t = G[ size_t( i ) * k + j ];
                for ( int q = 0; q < j; ++q ) t -= G[ size_t( i ) * k + q ] * G[ size_t( j ) * k + q ];
                G[ size_t( i ) * k + j ] = t / dj;
            }
        }
        for ( int i = 0; i < k; ++i ) {                  // forward
            double t = f[ i ];
            for ( int q = 0; q < i; ++q ) t -= G[ size_t( i ) * k + q ] * f[ q ];
            f[ i ] = t / G[ size_t( i ) * k + i ];
        }
        for ( int i = k - 1; i >= 0; --i ) {             // backward
            double t = f[ i ];
            for ( int q = i + 1; q < k; ++q ) t -= G[ size_t( q ) * k + i ] * f[ q ];
            f[ i ] = t / G[ size_t( i ) * k + i ];
        }
        return true;
    }

    /// the gauge of the solve: zero MEAN, the kernel of the laplacian
    static void center( std::vector<double> &v ) {
        const SI n = SI( v.size() );
        if ( n <= 0 ) return;
        const double s = mg_sum( n, [&]( SI i ) { return v[ i ]; } );
        const double mu = s / double( n );
        mg_for( n, [&]( SI i, int ) { v[ i ] -= mu; } );
    }

    // ---------------------------------------------------------------- the outer CG
    bool cg( const std::vector<double> &b, std::vector<double> &d ) {
        const SI n = lev[ 0 ].n;
        const bool PF = MgProf::on();
        Tk a = PF ? tk() : Tk{};
        auto tick_o = [&]( int k ) { if ( PF ) tick( a, pf.ot[ k ], pf.ol[ k ] ); };
        const bool FU = fuse;
        if ( FU ) {                                      // ( the vectors filled in parallel: sequential, 4 passes over n were ~1 ms each at 1e6 )
            d.resize( n ); cr.resize( n ); cp.resize( n ); cq.resize( n );
            mg_for( n, [&]( SI i, int ) { d[ i ] = 0; cr[ i ] = b[ i ]; } );
        } else {
            d.assign( n, 0.0 );
            cr.assign( b.begin(), b.begin() + n );
        }
        // ROW 0 IS NOT AN EQUATION ( `LinearSolver::solves`: rows 1.. hold, `d[ 0 ] = 0` ): its right-hand side becomes the one
        // that makes the system consistent, `-sum( b[ 1.. ] )`. A Newton step has it already; an adjoint's right-hand side does
        // not ( `Adjoint.h` ), and centering it instead solves another system ( wrong derivatives, measured: n = 24 )
        // ( `row_scale`: the remainder that makes it consistent is spread on the rows in proportion to their scales instead: the
        //   rounding of a sum over cells of 0.05 is 1e-17, the whole mass of a cell 1e-12 smaller -- on seed 0, or spread evenly,
        //   it asked such cells for 1e3 times their mass. Measured: a 3D cloud over 6 decades of radii stagnated on it )
        const bool W = SI( sc.size() ) == n;
        auto spread = [&]() {                            // ( `W`: `cr -= sum( cr ) sc / sum( sc )` )
            const auto sm = mg_sums<2>( n, [&]( SI i, std::array<double, 2> &acc ) { acc[ 0 ] += cr[ i ]; acc[ 1 ] += sc[ i ]; } );
            const double k = sm[ 1 ] > 0 ? sm[ 0 ] / sm[ 1 ] : 0.0;
            mg_for( n, [&]( SI i, int ) { cr[ i ] -= k * sc[ i ]; } );
        };
        if ( W ) {
            spread();
            cb.resize( n ); ct.resize( n );              // ( the right-hand side of the true residual, `FloorWatch` below )
            mg_for( n, [&]( SI i, int ) { cb[ i ] = cr[ i ]; } );
        } else {
            if ( n > 0 ) cr[ z0 ] = cr[ z0 ] - mg_sum( n, [&]( SI i ) { return cr[ i ]; } );
            center( cr );
        }
        if ( ! FU ) { cz.assign( n, 0.0 ); cp.assign( n, 0.0 ); cq.assign( n, 0.0 ); }

        // the cycle reads its right-hand side in `lev[ 0 ].b`: lent by a swap, not copied ( a copy is a sequential pass ). The
        // output is centered on the way out, in one parallel pass.
        auto precond = [&]( std::vector<double> &rr, std::vector<double> &zz ) {
            lev[ 0 ].b.swap( rr );
            cycle( 0 );                                  // with a single level, the direct solve of the bottom
            lev[ 0 ].b.swap( rr );
            tick_o( 3 );
            const auto &x = lev[ 0 ].x;
            const double mu = mg_sum( n, [&]( SI i ) { return x[ i ]; } ) / double( n );
            mg_for( n, [&]( SI i, int ) { zz[ i ] = x[ i ] - mu; } );
            tick_o( 4 );
        };
        // FUSED ( `fuse` ): the cycle, then ONE pass for the three sums that `z = x - mean( x )` and `rz = r.z` need ( `r.z = r.x - mean( x ) sum( r )` ),
        // `x` read as `x + y` when the post-smoothing left its last step ( `MgLevel::pend` ); `z` is never stored: `p = z + be p` recomputes it.
        // Per CG iteration, 4 + 4 launches per level against 7 + 6. The rounding of `rz` differs from the plain path's.
        double mu = 0;
        auto precond_fused = [&]() {
            lev[ 0 ].b.swap( cr );
            cycle( 0 );
            lev[ 0 ].b.swap( cr );
            tick_o( 3 );
            const auto &x = lev[ 0 ].x; const auto &y = lev[ 0 ].y;
            const bool pe = lev[ 0 ].pend;
            const auto sm = mg_sums<3>( n, [&]( SI i, std::array<double, 3> &acc ) {
                const double xi = pe ? x[ i ] + y[ i ] : x[ i ];
                acc[ 0 ] += xi; acc[ 1 ] += cr[ i ] * xi; acc[ 2 ] += cr[ i ];
            } );
            mu = sm[ 0 ] / double( n );
            tick_o( 4 );
            return sm[ 1 ] - mu * sm[ 2 ];
        };
        auto new_direction = [&]( double be ) {          // `p = ( x - mu ) + be p`
            const auto &x = lev[ 0 ].x; const auto &y = lev[ 0 ].y;
            const bool pe = lev[ 0 ].pend;
            mg_for( n, [&]( SI i, int ) { const double xi = pe ? x[ i ] + y[ i ] : x[ i ]; cp[ i ] = ( xi - mu ) + be * cp[ i ]; } );
        };

        // ( `row_scale`: the norm of the stop weighted by `1 / s_i^2`, see `LinearSolver`; the absolute `floor` is then left out )
        auto iw = [&]( SI i ) { return sc[ i ] > 0 ? 1 / ( sc[ i ] * sc[ i ] ) : 0.0; };
        auto norm2 = [&]( const std::vector<double> &v ) { return W ? mg_sum( n, [&]( SI i ) { return v[ i ] * v[ i ] * iw( i ); } ) : dot( v, v ); };
        const double bb = norm2( cr );
        if ( ! ( bb > 0 ) ) return true;                 // nothing to solve

        // ---- THE GALERKIN START on the recycled subspace: `x0 = U ( U^t A U )^-1 U^t b` is the best
        // approximation in `span( U )` in the energy norm, and its residual comes out of the same
        // computation: `r0 = b - ( AU ) y`. The price is `k` matrix-vector products.
        if ( recycle > 0 && ! Uv.empty() ) {
            const int k = int( Uv.size() );
            AUv.resize( k );
            for ( int j = 0; j < k; ++j ) {
                AUv[ j ].resize( n );
                matvec( lev[ 0 ], Uv[ j ], AUv[ j ] );
            }
            std::vector<double> G( size_t( k ) * k ), f( k );
            for ( int j = 0; j < k; ++j ) {
                f[ j ] = dot( Uv[ j ], cr );
                for ( int l = 0; l <= j; ++l ) {
                    const double g = dot( Uv[ j ], AUv[ l ] );
                    G[ size_t( j ) * k + l ] = g;
                    G[ size_t( l ) * k + j ] = g;
                }
            }
            if ( solve_dense( G, f, k ) ) {
                mg_for( n, [&]( SI i, int t ) {
                    double sx = 0, sr = 0;
                    for ( int j = 0; j < k; ++j ) { sx += f[ j ] * Uv[ j ][ i ]; sr += f[ j ] * AUv[ j ][ i ]; }
                    d[ i ] = sx;
                    cr[ i ] -= sr;
                } );
                center( d );
                if ( W ) spread(); else center( cr );
            }
        }

        // ( `floor`: a correction stops where the solve it corrects stopped; already there, it costs no cycle )
        const double tl = rel_tol > 0 ? rel_tol : tol;   // ( `LinearSolver::rel_tol` )
        const double target = W ? tl * tl * bb : std::max( tl * tl * bb, floor * floor );
        double rr = norm2( cr );
        double rz = 0;
        FloorWatch fw;
        fw.period = watch;
        double best_tr = 1e300;
        bool at_floor = false, improved = false;
        if ( W && watch > 0 ) {                          // ( the start is the first best iterate )
            db.resize( n );
            matvec( lev[ 0 ], d, ct );
            best_tr = mg_sum( n, [&]( SI i ) { const double ri = cb[ i ] - ct[ i ]; db[ i ] = d[ i ]; return ri * ri * iw( i ); } );
        }
        if ( rr > target ) {
            tick_o( 7 );
            if ( FU ) {
                rz = precond_fused();
                new_direction( 0.0 );
            } else {
                precond( cr, cz );
                cp = cz;
                rz = dot( cr, cz );
            }
            tick_o( 7 );
        }
        int it = 0;
        const int mi = max_iter > 0 ? max_iter : maxit;  // ( `LinearSolver::max_iter` )
        for ( ; it < mi && rr > target; ++it ) {
            const double c0 = mg_now();
            double pq;
            if ( FU ) {                                  // ( the product and `p.q` in one pass )
                const MgLevel &v = lev[ 0 ];
                // the 32-bit pattern of the compact copy ( same entries ) with the double values: 12 bytes an entry against 16
                auto prod = [&]( const auto *row, const auto *col ) {
                    return mg_sum( n, [&]( SI i ) {
                        double s = v.dia[ i ] * cp[ i ];
                        for ( SI e = SI( row[ i ] ); e < SI( row[ i + 1 ] ); ++e ) s -= v.val[ e ] * cp[ SI( col[ e ] ) ];
                        cq[ i ] = s;
                        return cp[ i ] * s;
                    } );
                };
                pq = v.cm.on ? prod( v.cm.row.data(), v.cm.col.data() ) : prod( v.row, v.col );
                tick_o( 0 );
            } else {
                matvec( lev[ 0 ], cp, cq );
                tick_o( 0 );
                pq = dot( cp, cq );
            }
            const double c1 = mg_now();
            prof[ 10 ] += c1 - c0;
            tick_o( 1 );
            if ( ! ( pq > 0 ) ) break;                   // the direction is in the kernel: done
            const double al = rz / pq;
            rr = mg_sum( n, [&]( SI i ) {
                d[ i ] += al * cp[ i ];
                cr[ i ] -= al * cq[ i ];
                return W ? cr[ i ] * cr[ i ] * iw( i ) : cr[ i ] * cr[ i ];
            } );
            tick_o( 2 );
            if ( rr <= target ) { ++it; break; }
            // THE FLOOR ( `Linear.h::FloorWatch`, the card's rule too ): in the norm of the rows' scales, the true residual every
            // `period` iterations; the solve stops when it no longer goes down ( the updated one goes on down, the true one is stuck
            // at the rounding of the rows of the smallest cells )
            // ( the BEST ITERATE is kept, by its true residual, and answered at the floor: past it the true residual may go up again )
            if ( W && watch > 0 && ( it + 1 ) % watch == 0 ) {
                matvec( lev[ 0 ], d, ct );
                const double tr = mg_sum( n, [&]( SI i ) { const double ri = cb[ i ] - ct[ i ]; return ri * ri * iw( i ); } );
                if ( tr < best_tr ) { best_tr = tr; improved = true; mg_for( n, [&]( SI i, int ) { db[ i ] = d[ i ]; } ); }
                const int v = fw.check( tr, target );
                if ( v == FloorWatch::FLOOR ) {             // ( none better than the start: the last one, as at `maxit` )
                    at_floor = true;
                    if ( improved ) { mg_for( n, [&]( SI i, int ) { d[ i ] = db[ i ]; } ); rr = best_tr; } else rr = tr;
                    ++it;
                    break;
                }
                if ( v == FloorWatch::DONE ) { rr = tr; ++it; break; }
            }
            const double c2 = mg_now();
            double rz2;
            if ( FU ) rz2 = precond_fused();
            else      precond( cr, cz );
            const double c3 = mg_now();
            prof[ 11 ] += c3 - c2;
            if ( ! FU ) rz2 = dot( cr, cz );
            tick_o( 5 );
            const double be = rz != 0 ? rz2 / rz : 0.0;
            rz = rz2;
            if ( FU ) new_direction( be );
            else      mg_for( n, [&]( SI i, int ) { cp[ i ] = cz[ i ] + be * cp[ i ]; } );
            tick_o( 6 );
            prof[ 12 ] += ( c2 - c1 ) + ( mg_now() - c3 );
        }
        if ( PF ) { a = tk(); pf.iters += it; }
        st.nb_iter += it;
        last_residual = std::sqrt( W ? dot( cr, cr ) : rr );
        // THE SOLUTION JOINS THE SUBSPACE, in the zero-mean gauge: the one it is solved in, so the one `U` lives in ( not a
        // correction, under a `floor`: it would push a Newton direction out )
        if ( recycle > 0 && ! ( floor > 0 ) ) {
            if ( FU && int( Uv.size() ) >= recycle && SI( Uv.front().size() ) == n ) {   // ( the oldest vector reused, filled in parallel )
                std::rotate( Uv.begin(), Uv.begin() + 1, Uv.end() );
                std::vector<double> &u = Uv.back();
                mg_for( n, [&]( SI i, int ) { u[ i ] = d[ i ]; } );
            } else {
                if ( int( Uv.size() ) >= recycle ) Uv.erase( Uv.begin() );
                Uv.push_back( d );
            }
        }
        // WE RETURN THE GAUGE `d[ 0 ] = 0`: see the header
        const double d0 = d[ z0 ];
        mg_for( n, [&]( SI i, int ) { d[ i ] -= d0; } );
        tick_o( 7 );
        const double err = std::sqrt( rr / bb );
        st.worst = std::max( st.worst, err );
        return err < 1 || rr <= target || at_floor;      // ( at its floor a solve has done what a double can: its answer is taken )
    }
};

} // namespace sdotplan
} // namespace sdot
