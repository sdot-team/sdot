#pragma once

// =====================================================================================
// THE LINEAR SOLVERS OF THE TRANSPORT: `L d = b` on the reduced system, the gauge `d_0 = 0` being
// their responsibility. The linear solver is not the subject of the study and must not become
// it: they are header-only libraries, in ONE domain unit compiled once
// ( `Linear.cpp`, named by `FfiCode( sources = ... )` ) and linked by the kernel that calls them --
// Eigen has no business being in every generated unit.
//
//   CHOLESKY  Eigen `SimplicialLDLT`, AMD reordering, the symbolic analysis redone ONLY
//             when the pattern changes. Exact, scalar and sequential: an OPTION ( tiny systems, tests ).
//   MG        the in-house multigrid ( `Multigrid.h` ): classical coarsening ( PMIS + extended+i ), Chebyshev
//             smoother, direct bottom, and a hierarchy and a recycled subspace REUSED from one Newton iteration to the
//             next. Parallel on loom's thread pool, no OpenMP. THE DEFAULT everywhere.
//   CG        the conjugate gradient preconditioned by Jacobi, written here: what remains when Eigen
//             is not there ( `__has_include` ). Five times slower than Cholesky, but
//             always available.
//
// AUTO is the multigrid ( see `bare_linear_solver` in `Linear.cpp` for the measures ).
// =====================================================================================

#include "Laplacian.h"
#include <memory>

namespace sdot {
namespace sdotplan {

/// ( 2 was `AMG`, AMGCL, gone: the values are those `SdotPlanNd.py` passes )
enum class Lin : int { AUTO = 0, CHOLESKY = 1, CG = 3, MG = 4 };

/// what a linear solver reports, accumulated over all its solves.
struct LinearStats {
    double t_build = 0;        ///< the shaping of the matrix ( CRS, triplets )
    double t_hierarchy  = 0;        ///< the multigrid hierarchy, or the symbolic analysis
    double t_res   = 0;        ///< the solve proper ( or factorization + back-substitution )
    int    nb_hierarchies = 0;        ///< how many hierarchies / analyses
    int    nb_iter = 0;        ///< CG iterations, in all
    double worst    = 0;        ///< the worst relative residual returned
    double total() const { return t_build + t_hierarchy + t_res; }
};

struct LinearSolver {
    virtual ~LinearSolver() {}
    /// `d[ 0 ] == 0` on output. Returns `false` if the solver could not.
    virtual bool solves( const Laplacian &L, const std::vector<double> &b, std::vector<double> &d ) = 0;
    virtual const char *name() const = 0;
    /// the ORDER OF THE TREE: `rank_of[ i ]` is the rank of seed `i` in the BSP tree ( consecutive ranks are neighbours in
    /// space ). Only the multigrid uses it ( aggregation by rank ); called once, before the first solve.
    virtual void order( const std::vector<SI> &rank_of ) { (void) rank_of; }
    /// `true`: the caller should assemble its laplacian of `n` seeds BY RANK ( `Laplacian::assemble( n, fa, &rank_of )`, the order given to
    /// `order` ): the multigrid solves in that order, and would otherwise copy the matrix into it
    virtual bool wants_rank( SI n ) const { (void) n; return false; }
    LinearStats st;
    /// an ABSOLUTE residual under which an iterative solve stops, whatever its right-hand side ( 0: none ). The sweeps of
    /// `Groups.h` set it to what their first solve reached: a correction needs no more accuracy than the solve it corrects
    double floor = 0;
    /// a RELATIVE residual for the next solves instead of the solver's own ( 0: its own ). `Groups.h`'s linear view solves
    /// loosely, then refines on the exact residual of the frames
    double rel_tol = 0;
    /// ... and at most this many iterations ( 0: the solver's own )
    int    max_iter = 0;
    /// THE SCALE OF EACH ROW, by seed ( null: none ): an iterative solve then stops on `| r_i / s_i |_2 <= tol | b_i / s_i |_2`
    /// instead of `| r |_2 <= tol | b |_2` ( a row with `s_i <= 0` is left out ). Newton gives the cells' masses: a cell's mass must
    /// move as asked RELATIVELY to itself, and a plain 2-norm, ruled by the large cells, leaves the rows of cells 1e-12 smaller unsolved
    /// ( a cloud over 6 decades of radii, measured: steps refused at 1e-10, stagnation; exact solves converge ). Direct solvers ignore it
    const std::vector<double> *row_scale = nullptr;
    /// the absolute residual the last solve reached ( 0: not reported, a direct solver )
    double last_residual = 0;
};

/// THE FLOOR OF A SOLVE IN THE NORM OF THE ROWS' SCALES ( `LinearSolver::row_scale` ): the residual a CG updates drifts from the
/// true one, and for rows of cells 1e-21 the true one has a floor -- the rounding of `( L x )_i`, `eps |c_ij| |x|`, is the whole mass
/// of such a cell ( spike3 1e5, the Voronoi start: true weighted residual stuck at 1e-1 after 3000 card iterations while the updated
/// one went on down; the CPU's multigrid ran its 20000 iterations on two such systems, 35 s of the 37 of the linear solves ). So every
/// `period` iterations the TRUE residual is computed ( watched only: replacing the updated one by it feeds the iteration that noise, and it
/// diverged ): under the target the solve is done, and when it has not been divided by `1 / gain` over `patience` checks the floor is
/// reached and the solve stops there ( what it reached is the answer, as at the maximum of iterations ). The card's `Linear2D.cuh` holds
/// it; one matrix-vector product per check.
struct FloorWatch {
    int    period   = 32;
    int    patience = 4;
    double gain     = 0.5;
    double best     = 1e300;
    int    since    = 0;
    enum { GO_ON = 0, DONE = 1, FLOOR = 2 };
    /// `rr`: the true squared residual of this check, `target` the squared one the solve wants
    int check( double rr, double target ) {
        if ( rr <= target ) return DONE;
        if ( rr < gain * gain * best ) { best = rr; since = 0; return GO_ON; }
        return ++since >= patience ? FLOOR : GO_ON;
    }
};

/// the settings of the solvers that have some ( `0` / `-1`: the default of the solver )
struct LinearOptions {
    double tol = 0;           ///< MG, CG: the RELATIVE residual to reach ( MG default: 1e-6 )
    int    mg_recycle = -1;   ///< MG: solutions kept for the start by projection ( default 2, 0: off )
    int    mg_nu = 0;         ///< MG: Chebyshev smoothing steps per level ( default 1 )
    int    mg_stop = 0;       ///< MG: coarsening stops under this many unknowns ( default 200 )
    int    mg_rebuild = 0;    ///< MG: the hierarchy is rebuilt every that many solves ( default 4 )
    int    mg_agg = -1;       ///< MG: levels coarsened aggressively ( -1: 1 in 3D, 0 in 2D; 1 in 2D is the low-memory option, see `Multigrid.h` )
};

/// THE solver for `method` -- AUTO: the multigrid; a requested Cholesky that does not fit in the memory ( or is not compiled ) falls
/// back on the multigrid.
// the entry point of the unit: it lives in a shared library of its own (loom links the units of `sources` as libraries,
// once, instead of into every kernel), and kernels are compiled with `-fvisibility=hidden` -- so it is said exported,
// on this declaration which the kernel and the unit both see
__attribute__(( visibility( "default" ) ))
std::unique_ptr<LinearSolver> linear_solver( Lin method, SI n, int dim, const LinearOptions &opts = {} );

/// the compiled methods ( a mask: bit `int( Lin::X )` )
int available_linear_methods();

} // namespace sdotplan
} // namespace sdot
