"""THE SOLUTION of a semi-discrete transport in dimension `d >= 2`: the weights of a power
diagram such that the mass of each cell against the target density equals the mass of the
matching dirac.

It is requested from an `OtProblem`, and in no other way:

    sol = OtProblem( SumOfDiracs( pos ), image ).solve()
    sol = ot_solve( SumOfDiracs( pos ), image )        # the same, for a transport solved ONCE

THE WHOLE FIT IS IN C++ ( `sdot/sdotplan/` ), in ONE `loom.ffi_call`: the starting point, the
damped Newton, its diagrams, the laplacian, the linear solver, the damping. Python only sets up
the problem and reads what comes out. That is what the `solvers_des_familles` bench concluded
( README § 3, § 7, § 9, § 10 ):

  * the DAMPED NEWTON of Kitagawa-Mérigot-Thibert wins everywhere, by 2x to 4x in diagrams as in
    time, against L-BFGS and the conjugate gradient on the dual, whatever their
    preconditioning -- the difficulty of semi-discrete transport is not the non-linearity of the
    dual, it is its NON-REGULARITY ( cells that empty out ), and a gradient step is crushed
    there just like a Newton step, only worse ( `sdotplan/Newton.h` );
  * the hessian is the laplacian of the Laguerre graph, assembled WITHOUT SORTING from the facets
    of the diagram that measured the residual -- one sweep delivers both ( `sdotplan/Sweep.h`,
    `sdotplan/Laplacian.h` ); sparse Cholesky in 2D, algebraic multigrid beyond and at large
    sizes ( `sdotplan/Linear.h` );
  * the trial step restarts from the last accepted step, never from 1 ( ten diagrams per step
    saved in the linear phase ); in 2D, the LIMITS of the cells being crushed along the
    direction replace blind trials ( `sdotplan/Bounds.h` ).

= On a CUDA card

The same solve, in ONE ffi call too, whose handler drives the Newton loop on the call's stream ( `gpu/Newton2D.cuh`, see
`_build_card` ): the tree's majorants, the cells, the laplacian, the linear solver ( the card's multigrid ) and the step all
run on the card, and the host only reads back the scalars it decides on -- so the solve runs under `jax.jit` as well. The
tree itself is one more card call just before ( `gpu/Bsp2D.cuh`, `AaBsp._init_on_card` ): under `jax.jit` it is part of
the jitted program, built at every call, from traced positions as well as from constant ones. It
takes 2D problems against a constant density ( a box, or a convex polygon the cells start from: `Polytope`, `ConvexHull` ), an
`Image` on a regular grid, isotropic gaussians or a triangle `Mesh`, with the width continuation of the CPU where there is one
( not for a polytope; for a mesh, its path toward its convex envelope, `sdotplan/convolved/Mesh.h` ), and 3D problems against a constant density ( a box or a convex polyhedron; the step `trials`,
as on the CPU; the cells of `gpu/Cell3D.cuh` ); anything else raises on a card ( the CPU solves it ).

= The starting point

Newton needs an ADMISSIBLE start ( no empty cell ). Voronoi is one as soon as the diracs are in
the domain; otherwise, or if the given weights empty a cell, the C++ itself picks the best of
the three -- the given weights, Voronoi, the SIMILARITY that brings the cloud back into the
domain -- and reports it ( `stats[ "start" ]` ). See `sdotplan/Solve.h`.

= What the solution CARRIES, and why it is not just a weight vector

`weights` is the answer when the seeds are distinct. When two seeds are `1e-8` apart, there is
no pair of `double`s that encodes the plane separating them to within `1e-9`: the bench
measured and computed it ( README § 23.11 ), and that is why a solver whose interface is `w`
plateaus around `1e-6` on a degenerate cloud. Such seeds are AGGREGATED ( `Iterative( aggregate =
True )`, the default; `sdotplan/Aggregation.h` ): a pair is merged when one ulp of its weights moves
more than `tol / 4` of mass between them ( read on the diagram: the facet's coefficient of the
laplacian times the spacing of the doubles at the weights ), exact duplicates are merged and kept
empty, the tests read the mass of each cluster, and the merged cells are re-split by their local
problem once the aggregated problem has converged. `stats[ "status" ]` is then
`"converged (aggregated)"`, `stats[ "residual" ]` the aggregated problem's residual and
`stats[ "residual_full" ]` the full one's -- the floor of the doubles, which no weight vector beats.
`clusters` says which seeds were merged ( `None` when none was ).

What it does not cost: the TRANSPORT COST is blind to this degeneracy ( § 23.12, relative gap
`1.2e-17` ), so anything that is a sum weighted by the masses -- the cost, the total mass, a
global moment -- need know nothing about it. What stays APPROXIMATE for the members of a cluster:
their own masses and barycentres ( `cell_masses`, `barycenters`: those of the returned weights,
within the floor for near-coincident seeds ), hence their part of `cost_and_position_grad` ( exact
for the cluster as a whole, not split between its members ).

EXACT DUPLICATES are a CONVENTION ( the plan is not differentiable there ): a cluster of diracs at
the same position is ONE dirac of the summed mass. The solver leaves the cell of a duplicate empty
( its weight `w_rep - gap` ) and the merged cell to its representative; the outputs then share that
cell: `cell_masses[ i ] = m_c nu_i / nu_c`, `barycenters[ i ]` the merged barycenter, for each
member -- and the derivatives are those of the merged problem ( `_share_duplicates`,
`_attach_derivatives` ). Only for duplicates found on the host ( not under `jax.jit` ).

= A single diagram

The positions are the CONSTANTS of the fit: the diagram is built ONCE ( its tree included ), and
the solver only SETS the trial weights on it -- which, for BSP storage, recomputes the weight
upper bound of each node and nothing else. What it writes ( the sorted weights, the upper
bounds ) are OUTPUTS of the call, taken back by the diagram afterwards: the inputs of a call
are read-only.

`PowerDiagram` and `Cell` are ON-DEMAND TOOLS: `sol.power_diagram()` builds them for drawing or
for a functional that was not anticipated. Nothing in the solve goes through them on the
Python side.
"""

import copy
import os
import sys
import warnings

import numpy as np

import loom
from loom.compilation.FfiCode import FfiCode
import loom
from loom.tensor import Axis, CtShapeVar, IntTensor, RealTensor, ShapeVar, Tensor
from loom.util import Aggregate

from .CellScratch import fp_size
from .PowerDiagram import PowerDiagram
from .drawing.Displayable import Displayable


# what `stats` carries, in the order of `sdotplan/Solve.h::Stat`
_STATS = [ "status", "residual", "residual0", "nb_iter", "nb_diag", "nb_backtracks", "t_majorant", "t_diag", "t_asm", "t_lin", "t_lim", "eps",
           "domain_mass", "nb_overflowed", "nb_cell_lim", "nb_limit_rounds", "lin_nb_hierarchies", "lin_nb_iter", "lin_worst", "start", "t_total",
           "nb_continuation_steps", "min_start_mass", "it_switch", "it_double", "scratch_bytes",
           "nb_clusters", "nb_aggregated", "nb_duplicates", "residual_full", "nb_polish" ]
# one row of `history`, in the order of `sdotplan/Solve.h::Hist`
_HISTORY = [ "step", "t", "residual_l2", "min_measure", "max_abs_residual", "nb_diag", "nb_evals", "s" ]
_STATUS = { 0: "running", 1: "converged", 2: "max iterations", 3: "stagnation", 4: "linear solver failure", 5: "card capacity",
            6: "failure", 7: "converged (aggregated)" }
_START = { 0: "weights0", 1: "voronoi", 2: "similarity", 3: "balls" }
_LIN = { "auto": 0, "cholesky": 1, "cg": 3, "mg": 4 }
_STEP = { "trials": 0, "limits": 1, "search": 2, "optimal": 3 }
_RESIDUAL = { "lin": 0, "log": 1, "power": 2 }
_CONTINUATION = { "never": 0, "auto": 1, "always": 2 }
#: `Tuning.spread_matrix`: off, or how the width follows the way ( `sdotplan/spread/SpreadRules.h::SpreadOptions::Way`, plus one )
_SPREAD = { False: 0, True: 1, "walls": 1, "cells": 2 }

#: THE AGGREGATION ( `sdotplan/Aggregation.h` ): a pair is merged when one ulp of its weights moves more than `tol / margin` of
#: mass between them -- a pair lands at best within half an ulp step ( 0.43 of it measured on `lines_equal` ), 4 leaves room
#: for Newton's own landing ( `Tuning( aggregation_margin = ... )` )
_AGGREGATE_MARGIN = 4.0
#: exact duplicates: `w_dup = w_rep - gap`, `gap` this fraction of the squared extent of the cloud -- any gap empties the cell of
#: a duplicate, this one is far above the rounding of the cells' cuts ( the generic 3D cell mistakes a gap under ~1e-14 |p|^2 )
_DUPLICATE_GAP = 1e-6


#: the outputs whose derivative `_attach_derivatives` attaches
_DERIVED = ( "weights", "cell_masses", "cost", "barycenters" )


def _traced( v ):
    """whether an input ( an `Aggregate`, searched through, or a `Tensor` ) is traced -- `storage.traces`: what an autodiff RECORDS,
    a jax tracer, but also a torch tensor that `requires_grad`, which `loom.is_traced` leaves out ( for torch, it only means a
    `torch.func` transform )"""
    if isinstance( v, Aggregate ):
        return any( _traced( w ) for w in vars( v ).values() )
    return isinstance( v, Tensor ) and v.is_defined and bool( v.storage.traces or loom.is_traced( v.raw ) )


def _origin_as_shift( problem ):
    """THE DERIVATIVE WITH RESPECT TO THE ORIGIN OF THE TARGET ( an `Image`, a `Box` ), by translation: the cost is invariant under a
    translation of everything, so the target moved by `s` is the diracs moved by `- s` -- same weights, masses and cost, and the
    barycenters move with the target. The derivative is therefore written with the origin DETACHED and the diracs at `p - s`,
    `s = o - stop_gradient( o )` ( worth zero, carrying the derivative of `o` ), then `s` is added to the barycenters -- no kernel
    has to differentiate the geometry of the pixels. `( problem, s )`: the problem to differentiate, and `s`
    ( a raw array ) -- or `( problem, None )` when the origin is not traced."""
    dst = problem.target
    o = getattr( dst, "origin", None )
    if not isinstance( o, Tensor ) or not o.is_defined or not ( o.storage.traces or loom.is_traced( o.raw ) ):
        return problem, None
    from loom import stop_gradient
    o0 = stop_gradient( o )
    shift = o.raw - o0.raw
    target = copy.copy( dst )
    target.origin = o0
    source = copy.copy( problem.source )
    p = problem.source.positions.raw
    if isinstance( p, np.ndarray ) and not isinstance( shift, np.ndarray ) and not loom.is_traced( shift ):
        from .groups import _arr                      # host diracs, a Torch origin: the diracs in its framework ( Jax mixes alone )
        p = _arr( shift, p )
    source.positions = RealTensor[ source.num_dirac, source.dim ]( p - shift[ None, : ] )
    moved = copy.copy( problem )
    moved._source, moved._target = source, target
    return moved, shift


def _periodicity_of( problem ):
    """the periodicity of a problem, `None` when there is none"""
    p = getattr( problem, "periodicity", None )
    return None if p is False else p


def _static_value( v ):
    """the value of `v` as a float when it is known on the host, even under a trace: a host array, a tracer of a differentiation
    ( Jax's `jvp` / `vjp`, Torch's `torch.func.grad`: its primal is concrete ), a constant of a `jit` ( a literal the trace only
    wraps ). `None` when it is only known when the traced function runs ( an argument of a `jit`, a batch of a `vmap` )."""
    from loom.tensor.host import to_host     # a cupy array refuses `np.asarray`
    for _ in range( 16 ):                    # ( nested transforms: one layer per turn )
        if not loom.is_traced( v ):
            return float( np.asarray( to_host( v ) ).reshape( -1 )[ 0 ] )
        nxt = None
        try:
            if hasattr( v, "to_concrete_value" ):                    # Jax: a differentiation's primal
                nxt = v.to_concrete_value()
            if nxt is None and hasattr( v, "get_const" ):            # Jax: a constant of a `jit`
                nxt = v.get_const()
            if nxt is None and not hasattr( v, "to_concrete_value" ):  # Torch: a `torch.func` wrapper, unless it is a batch
                import torch
                f = torch._C._functorch
                if not f.is_batchedtensor( v ):
                    nxt = f.get_unwrapped( v )
        except ( AttributeError, ImportError, RuntimeError, TypeError ):
            nxt = None
        if nxt is None:
            return None
        v = nxt
    return None


def _declared_mass( dist ):
    """`( value, raw )`: the mass a distribution is normalized to -- its `target_mass`, or its own mass when it has none -- as a
    float when it is known on the host ( `_static_value` ), else `None`; and the raw array it was read from ( a tracer )"""
    tm = getattr( dist, "target_mass", None )
    v = tm.raw if tm is not None and tm.is_defined else getattr( dist.mass, "raw", dist.mass )
    return _static_value( v ), v


def _sink_of( problem ):
    """`0.0` ( the weight of the sink ) when the transport is PARTIAL -- the source weighs less than the target ( `target_mass` ),
    and the rest of the target goes to a sink: the cells are capped by balls ( `PowerDiagram( sink_weight = ... )` ) -- `None`
    when the masses balance. Two equal `target_mass` balance exactly; otherwise up to a relative `1e-12`.

    The choice picks the kernels, so it is made on the host, also under a trace: from the masses' values when they are known there
    ( `_static_value` ), or from the same traced value on both sides ( balanced ). Otherwise it can not be made, and solving the
    balanced problem in place of a partial one would be wrong without a word: an error says how to declare the masses."""
    known = getattr( problem, "_sink_decision", None )         # ( decided before the problem was detached, `OtProblem._detached` )
    if known is not None:
        return known[ 0 ]
    ( ms, rs ), ( mt, rt ) = _declared_mass( problem.source ), _declared_mass( problem.target )
    if ms is None or mt is None:
        if rs is rt:
            return None
        which = " and ".join( n for n, m in ( ( "the source", ms ), ( "the target", mt ) ) if m is None )
        raise ValueError( f"OtProblem: the mass of { which } is only known when the traced function runs ( a `target_mass` passed "
                          "as an argument of a `jit`, a `vmap`, or `target_mass = None` with traced weights ), and it decides between "
                          "the balanced and the partial transport, which take different kernels. Give a concrete `target_mass` "
                          "( a Python float, or a constant closed over by the `jit` ) to both distributions -- the masses can still "
                          "be traced, they are then normalized to it -- or the same traced value to both ( balanced )." )
    if ms == mt or abs( ms - mt ) <= 1e-12 * max( abs( ms ), abs( mt ) ):
        return None
    if ms > mt:
        raise NotImplementedError( f"partial transport: the source ( mass { ms :g} ) weighs more than the target ( { mt :g} ) -- "
                                   "only the other way round for now ( a lighter source, the rest of the target to a sink )" )
    return 0.0


def _grid_source( dist ):
    """the source when it is the diracs of a grid ( `SumOfDiracsOnAGrid` ), else `None`"""
    from .distributions.SumOfDiracsOnAGrid import SumOfDiracsOnAGrid
    return dist if isinstance( dist, SumOfDiracsOnAGrid ) else None


def _grid_path_refusal( problem ):
    """why the grid's diagram ( `PowerDiagram_Grid` ) does not take this problem ( `_grid_path` ), `None` if it does"""
    src = problem.source
    if not loom.resolved_device().is_cpu:
        return "the grid's diagram is the CPU's"
    if int( src.nb_dims.value ) not in ( 2, 3 ):
        return "the grid's diagram is 2D or 3D"
    if _periodicity_of( problem ) is not None:
        return "a periodicity: the grid's diagram has none yet"
    if getattr( problem, "radial_func", None ) is not None:
        return "a radial integrand: the grid's diagram has none"
    if _sink_of( problem ) is not None:
        return "a sink ( partial transport ): the grid's diagram has none"
    if any( loom.is_traced( getattr( x, "raw", x ) ) for x in ( src.weights, src.origin, src.frame ) if getattr( x, "is_defined", True ) ):
        return "traced masses or grid geometry ( a derivative is solved on positions )"
    return None


def _grid_path( problem ):
    """the grid's diagram ( `PowerDiagram_Grid` ) takes this problem: the CPU, 2D or 3D, no periodicity, sink nor radial integrand,
    masses that do not trace ( a derivative is solved on positions )"""
    src = problem.source
    if not loom.resolved_device().is_cpu or int( src.nb_dims.value ) not in ( 2, 3 ):
        return False
    if _periodicity_of( problem ) is not None or getattr( problem, "radial_func", None ) is not None:
        return False
    if _sink_of( problem ) is not None:
        return False
    return not any( loom.is_traced( getattr( x, "raw", x ) ) for x in ( src.weights, src.origin, src.frame ) if getattr( x, "is_defined", True ) )


def _dedicated_grid( src, dst, tun, why = None ):
    """`{ N, Nb, h, origin, kind, prm }` when the dedicated solver of a grid applies ( `grid/GridNewton2D.h` ): 2D, N x Nb seeds
    ( any sizes: a coarse level has ceil( N / 2^l ) x ceil( Nb / 2^l ) cells of side 2^l h over the same box ), square cells along the
    axes, the target's support the box of the grid; `None` otherwise
    ( `Tuning( grid_solver = "dedicated" )`: an error saying why ). `kind` says who integrates ( `grid/GridDensities.h` ):
    "unit" ( a uniform density ), "image" ( constant pixels along the axes: `prm` = nx, ny, their physical edges, their
    values ), "gauss" ( at most 8 isotropic gaussians: `prm` = k, then cx, cy, sigma, mass for each ), or "cells" ( sdot's
    cells, any density )"""
    def no( reason ):
        if tun.grid_solver == "dedicated":
            raise ValueError( f"Tuning( grid_solver = 'dedicated' ): { reason }" )
        if why is not None:                              # ( said by the caller: `stats[ "grid_fallback" ]` )
            why.append( reason )
        return None
    if tun.grid_solver == "cells":
        return None
    g = src.grid
    if len( g.shape ) == 3:
        return _dedicated_grid3( src, dst, tun, no )
    if len( g.shape ) != 2:
        return no( "2D or 3D only" )
    N, Nb = int( g.shape[ 0 ] ), int( g.shape[ 1 ] )
    if N < 1 or Nb < 1:
        return no( f"a non-empty grid ( got { g.shape } )" )
    h = float( g.cell_frame[ 0, 0 ] )
    if not ( h > 0 and np.allclose( g.cell_frame, h * np.eye( 2 ), rtol = 0, atol = 1e-14 * h ) ):
        return no( "square cells along the axes" )
    from .PowerDiagram import axis_aligned_box
    support = dst.bounding_half_spaces()
    box = None if support is None else axis_aligned_box( *support )
    lo, hi = g.origin, g.origin + np.array( [ N, Nb ] ) * h
    if box is None or box[ 2 ].any() or not ( np.allclose( box[ 0 ], lo, rtol = 0, atol = 1e-12 * max( N, Nb ) * h ) and np.allclose( box[ 1 ], hi, rtol = 0, atol = 1e-12 * max( N, Nb ) * h ) ):
        return no( "the support of the target must be the box of the grid" )
    kind, prm = _grid_density( dst )
    return dict( N = N, Nb = Nb, h = h, origin = np.asarray( g.origin, dtype = float ), kind = kind, prm = prm )


def _dedicated_grid3( src, dst, tun, no ):
    """`_dedicated_grid` in 3D ( `grid/GridNewton3D.h` ): `{ N: [ 3 ], h, origin, kind, dims: 3 }`, `kind` "unit" ( the uniform density, by
    the octant pieces ) or "cells" ( any density, by sdot's cells )"""
    g = src.grid
    N = [ int( x ) for x in g.shape ]
    if min( N ) < 1:
        return no( f"a non-empty grid ( got { g.shape } )" )
    h = float( g.cell_frame[ 0, 0 ] )
    if not ( h > 0 and np.allclose( g.cell_frame, h * np.eye( 3 ), rtol = 0, atol = 1e-14 * h ) ):
        return no( "cubic cells along the axes" )
    from .PowerDiagram import axis_aligned_box
    support = dst.bounding_half_spaces()
    box = None if support is None else axis_aligned_box( *support )
    lo, hi = g.origin, g.origin + np.array( N ) * h
    if box is None or box[ 2 ].any() or not ( np.allclose( box[ 0 ], lo, rtol = 0, atol = 1e-12 * max( N ) * h ) and np.allclose( box[ 1 ], hi, rtol = 0, atol = 1e-12 * max( N ) * h ) ):
        return no( "the support of the target must be the box of the grid" )
    kind, _ = _grid_density( dst )
    # ( 3D: the uniform density by the octant pieces, any other by sdot's cells )
    return dict( N = N, h = h, origin = np.asarray( g.origin, dtype = float ), kind = "unit" if kind == "unit" else "cells", prm = None, dims = 3 )


def _card_grid( problem, settings ):
    """`_dedicated_grid`'s dict when the CARD's grid solver takes this problem ( `gpu/GridNewton2D.cuh` ): a CUDA device, the
    dedicated solver's conditions, no periodicity, sink nor radial integrand, masses that do not trace, and a density the card
    integrates by itself -- uniform, an `Image` on a regular grid ( uniform knots ), isotropic gaussians. For an image, `prm`
    becomes `x0, y0, hx, hy, nx, ny` ( `geom` ) and the values ( C order ). `None` otherwise ( the card's generic Newton on the
    positions )."""
    if not getattr( loom.resolved_device(), "is_cuda_gpu", False ):
        return None
    src = problem.source
    if _grid_source( src ) is None or int( src.nb_dims.value ) != 2:
        return None
    if _periodicity_of( problem ) is not None or getattr( problem, "radial_func", None ) is not None or _sink_of( problem ) is not None:
        return None
    if any( loom.is_traced( getattr( x, "raw", x ) ) for x in ( src.weights, src.origin, src.frame ) if getattr( x, "is_defined", True ) ):
        return None
    tun = settings.tuning
    if tun.grid_solver == "cells":
        return None
    g = _dedicated_grid( src, problem.target, tun )
    if g is not None and g[ "kind" ] == "cells":
        q1 = _image_of_degree_1( problem.target )
        if q1 is not None:
            g = dict( g, kind = "image1", geom = [ 0.0, 0.0, 0.0, 0.0, q1[ 0 ], q1[ 1 ] ], prm = q1[ 2 ] )
            return g
    if g is None or g[ "kind" ] == "cells":
        if g is not None and tun.grid_solver == "dedicated":
            raise ValueError( "Tuning( grid_solver = 'dedicated' ) on the card: a uniform density, an `Image` on a regular grid or isotropic gaussians" )
        return None
    if g[ "kind" ] == "image":
        prm = g[ "prm" ]
        nx, ny = int( prm[ 0 ] ), int( prm[ 1 ] )
        kx, ky = prm[ 2 : 3 + nx ], prm[ 3 + nx : 4 + nx + ny ]
        hx, hy = ( kx[ -1 ] - kx[ 0 ] ) / nx, ( ky[ -1 ] - ky[ 0 ] ) / ny
        if not ( np.allclose( np.diff( kx ), hx, rtol = 1e-12, atol = 0 ) and np.allclose( np.diff( ky ), hy, rtol = 1e-12, atol = 0 ) ):
            if tun.grid_solver == "dedicated":
                raise ValueError( "Tuning( grid_solver = 'dedicated' ) on the card: an `Image` with uniform knots" )
            return None
        g = dict( g, geom = [ kx[ 0 ], ky[ 0 ], hx, hy, nx, ny ], prm = np.asarray( prm[ 4 + nx + ny : ], dtype = float ) )
    return g


def _potential_pixels( dst, settings ):
    """`( x0, y0, hx, hy, nx, ny )`, the pixels on which a dedicated 2D grid solve writes the potential integrals
    ( `Iterative( potential_integrals = True )`, `grid/PotentialPixels.h` ): an `Image( degree = 1 )` with uniform knots. `nx = 0`
    otherwise -- not asked, or left to `SdotPlanNd.potential_integrals` to compute afterwards"""
    none = [ 0.0, 0.0, 1.0, 1.0, 0, 0 ]
    q1 = _image_of_degree_1( dst ) if settings.potential_integrals else None
    if q1 is None:
        return none
    nx, ny, prm = q1
    kx, ky = prm[ : nx + 1 ], prm[ nx + 1 : nx + ny + 2 ]
    hx, hy = ( kx[ -1 ] - kx[ 0 ] ) / nx, ( ky[ -1 ] - ky[ 0 ] ) / ny
    if not ( np.allclose( np.diff( kx ), hx, rtol = 1e-12, atol = 0 ) and np.allclose( np.diff( ky ), hy, rtol = 1e-12, atol = 0 ) ):
        return none
    return [ float( kx[ 0 ] ), float( ky[ 0 ] ), float( hx ), float( hy ), nx, ny ]


def _image_of_degree_1( dst ):
    """`( nx, ny, prm )` of an `Image( degree = 1 )` along the axes ( `SplineGrid( degree = 1 )`: the bilinear interpolation of pixel
    values ) readable on the host -- `prm` its physical knots ( `nx + 1`, `ny + 1` ) then its Bernstein coefficients `[ nx, ny, 4 ]`
    ( `gpu/GridNewton2D.cuh::DensImage1` ) -- or `None`"""
    return _polynomial_image_2d( dst, degrees = ( 1, ) )


def _polynomial_image_2d( dst, degrees = ( 1, 2, 3 ) ):
    """`( nx, ny, prm )` of a 2D `Image( degree = P )`, `P` in `degrees`, along the axes, readable on the host: `prm` its physical knots
    ( `nx + 1`, `ny + 1` ) then its Bernstein coefficients `[ nx, ny, ( P + 1 )^2 ]` ( `gpu/Density2D.cuh::DensImage1` ) -- or `None`"""
    from loom.tensor.host import to_host
    from .distributions.Image import Image
    if not isinstance( dst, Image ) or not dst.is_polynomial or dst.degree not in degrees or dst.batch_axes or not dst.coeffs.is_defined:
        return None
    if loom.is_traced( dst.coeffs.raw ):
        return None
    geo = dst._grid_geometry()
    if geo is None or geo[ 0 ] != 2:
        return None
    d, frame, origin, lo, hi = geo
    f = np.diag( frame )
    if not ( np.all( frame == np.diag( f ) ) and np.all( f > 0 ) ):
        return None
    c = np.asarray( to_host( dst.coeffs.raw ), dtype = float )
    if c.ndim != 3 or c.shape[ 2 ] != ( dst.degree + 1 ) ** 2:
        return None
    nx, ny = c.shape[ :2 ]
    kn = np.asarray( to_host( dst.knots.raw ), dtype = float ).reshape( 2, -1 ) if dst.knots.is_defined else None
    kx = kn[ 0, : nx + 1 ] if kn is not None else np.arange( nx + 1, dtype = float )
    ky = kn[ 1, : ny + 1 ] if kn is not None else np.arange( ny + 1, dtype = float )
    return nx, ny, np.concatenate( [ origin[ 0 ] + f[ 0 ] * kx, origin[ 1 ] + f[ 1 ] * ky, c.reshape( -1 ) ] )


#: the robustness of the dedicated grid solvers, bit by bit ( `grid/GridSteps.h::Robust`: 1 the log residual, 2 the first step from
#: the last, 4 the fallback of a failed level, 8 a bad warm start, 16 the sdot cells blurred ( off ), 32 the generic solver after a
#: failure, 64 the card's image continuation ): all but 16, measured ( `fix-grid2d.md` )
_GRID_ROBUST_ALL = 111

#: the step of the dedicated grid solvers for `step = "auto"` ( `grid/GridSteps.h::GridStep` ), measured ( `experiments/grid_robust`,
#: `fix-grid-steps.md` )
_GRID_AUTO_STEP = { "cpu": "optimal", "card": "optimal" }


def _grid_robust_options( tun, step ):
    """`[ residual, robust, step ]`, the options of the grid solvers' Newton ( `grid/GridSteps.h` ): the residual of the tuning ( LIN or LOG:
    the power family is the generic solver's, LOG here ), in the iterations that crush a cell only ( no start phase:
    `residual_switch` is the generic solver's ); the step ( `_STEP`, `grid/GridSteps.h::GridStep` )"""
    return [ 0.0 if tun.residual == "lin" else 1.0, float( _GRID_ROBUST_ALL ), float( _STEP[ step ] ) ]


def _grid_density( dst ):
    """`( kind, prm )` of `_dedicated_grid`: how the dedicated solver integrates `dst`"""
    from loom.tensor.host import to_host
    from .distributions.Image import Image
    from .distributions.SumOfGaussians import SumOfGaussians
    def host( t ):
        return None if not t.is_defined or loom.is_traced( t.raw ) else np.asarray( to_host( t.raw ), dtype = float )
    if isinstance( dst, Image ) and not dst.is_polynomial and dst.values.is_defined and not dst.batch_axes:
        v = host( dst.values )
        geo = dst._grid_geometry()
        if v is not None and geo is not None and v.size > 0 and bool( np.all( v == v.reshape( -1 )[ 0 ] ) ):
            return "unit", None
        if v is None or v.ndim != 2 or geo is None:
            return "cells", None
        d, frame, origin, lo, hi = geo
        f = np.diag( frame )
        if not ( np.all( frame == np.diag( f ) ) and np.all( f > 0 ) ):
            return "cells", None
        nx, ny = v.shape
        kn = host( dst.knots ).reshape( 2, -1 ) if dst.knots.is_defined else None
        kx = kn[ 0, : nx + 1 ] if kn is not None else np.arange( nx + 1, dtype = float )
        ky = kn[ 1, : ny + 1 ] if kn is not None else np.arange( ny + 1, dtype = float )
        return "image", np.concatenate( [ [ nx, ny ], origin[ 0 ] + f[ 0 ] * kx, origin[ 1 ] + f[ 1 ] * ky, v.reshape( -1 ) ] )
    if isinstance( dst, SumOfGaussians ) and not dst.batch_axes:
        c, s = host( dst.positions ), host( dst.sigmas )
        if c is None or s is None or s.ndim != 1 or c.shape[ 0 ] > 8 or c.shape[ 0 ] == 0:
            return "cells", None
        k = c.shape[ 0 ]
        w = host( dst.weights ) if dst.weights.is_defined else np.ones( k )
        if w is None:
            return "cells", None
        return "gauss", np.concatenate( [ [ k ], np.stack( [ c[ :, 0 ], c[ :, 1 ], s, w ], axis = 1 ).reshape( -1 ) ] )
    return "cells", None


def _on_positions( problem ):
    """the same problem, the diracs of its grid given by their positions ( `SumOfDiracs` )"""
    res = copy.copy( problem )
    res._source = problem.source.as_sum_of_diracs().normalized_version()
    return res


def exact_duplicates( positions ):
    """THE EXACT DUPLICATES of a cloud `[ n, d ]` ( a host array ): `( dup, rep )`, each duplicate and the smallest index of
    the seeds at the same position ( empty arrays when there is none ). A hash of the coordinates' bits, sorted: 2.8 ms for
    1e5 seeds, 22 ms for 1e6 ( M-series ); the exact grouping only runs on the seeds whose hashes collide."""
    import numpy as np
    P = np.ascontiguousarray( np.asarray( positions, dtype = np.float64 ) ) + 0.0       # ( `+ 0.0`: -0.0 and 0.0 alike )
    n = P.shape[ 0 ]
    none = ( np.zeros( 0, dtype = np.int64 ), np.zeros( 0, dtype = np.int64 ) )
    if n < 2:
        return none
    bits = P.reshape( n, -1 ).view( np.uint64 )
    h = np.zeros( n, dtype = np.uint64 )
    for k, mul in zip( range( bits.shape[ 1 ] ), ( 0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9, 0xD6E8FEB86659FD93 ) ):
        h ^= bits[ :, k ] * np.uint64( mul )
        h ^= h >> np.uint64( 29 )
    order = np.argsort( h )
    s = h[ order ]
    eq = s[ 1: ] == s[ :-1 ]
    if not eq.any():
        return none
    cand = np.sort( order[ np.r_[ eq, False ] | np.r_[ False, eq ] ] )       # ( the colliding hashes only )
    _, inv = np.unique( P.reshape( n, -1 )[ cand ], axis = 0, return_inverse = True )
    inv = inv.reshape( -1 )
    first = np.full( int( inv.max() ) + 1, n, dtype = np.int64 )
    np.minimum.at( first, inv, cand )
    rep = first[ inv ]
    keep = rep != cand
    return cand[ keep ].astype( np.int64 ), rep[ keep ].astype( np.int64 )


def _duplicate_layout( n, dup, rep ):
    """THE MERGED CLOUD of a cloud with exact duplicates ( `exact_duplicates` ): `( keep, inv, members )` -- `keep` ( `[ k ]` ) the
    representative of each cluster ( its smallest index ), `inv` ( `[ n ]` ) the cluster of each seed, `members` ( `[ r, k ]` ) the
    seeds of each cluster by rank ( `members[ 0 ] == keep` ), `n` where a cluster has fewer than `r` of them ( a zero row, see
    `_cluster_sum` )."""
    root = np.arange( n, dtype = np.int64 )
    root[ dup ] = rep
    keep = np.nonzero( root == np.arange( n ) )[ 0 ]
    inv = np.searchsorted( keep, root )
    order = np.lexsort( ( np.arange( n ), inv ) )
    start = np.searchsorted( inv[ order ], np.arange( len( keep ) ) )
    rank = np.empty( n, dtype = np.int64 )
    rank[ order ] = np.arange( n ) - start[ inv[ order ] ]
    members = np.full( ( int( rank.max() ) + 1, len( keep ) ), n, dtype = np.int64 )
    members[ rank, inv ] = np.arange( n )
    return keep, inv, members


def _cluster_sum( raw, members ):
    """the sum over each cluster of `raw` ( `[ n, ... ]`, any framework, traced or not ) -- gathers only ( no scatter in every
    framework ), the missing members reading an appended zero row"""
    ext = loom.ops( raw ).concatenate( [ raw, raw[ :1 ] * 0 ], axis = 0 )
    out = ext[ members[ 0 ] ]
    for r in members[ 1: ]:
        out = out + ext[ r ]
    return out


#: the old arguments of `SdotPlanNd( src, dst, ... )`, and where they live now -- read by the
#: deprecated path ( see `__init__` )
_DEPRECATED_TO_TUNING = ( "accelerator", "memory", "step", "linear_solver", "mass_rtol", "t_min",
                          "max_backtracks", "restart_factor", "conv_start", "conv_ratio", "conv_min",
                          "conv_threshold" )


def _refuse_a_lost_card():
    """A CARD THAT JAX COULD NOT OPEN ( a driver updated without a reboot: "Driver/library version mismatch" ) leaves Jax on the CPU
    without a word, and a solve meant for the card runs on the CPU ( lmo, 2026-12-05: hours of "card" runs were CPU ones ): raised
    here. Not when the CPU was asked for ( `LOOM_DEVICE=cpu`, `JAX_PLATFORMS=cpu`: Jax then does not try the card ), nor when the
    machine has no card ( Jax's CUDA plugin without a device: a warning only ). `LOOM_DEVICE=cuda` refuses at Jax's first call."""
    if os.environ.get( "LOOM_DEVICE", "" ).lower() == "cpu" or "jax" not in sys.modules:
        return
    try:
        from jax._src import xla_bridge
        err = getattr( xla_bridge, "_backend_errors", {} ).get( "cuda" )
    except Exception:
        return
    if not err:
        return
    if any( k in str( err ) for k in ( "NO_DEVICE", "no CUDA-capable device", "No visible GPU" ) ):
        warnings.warn( f"sdot: Jax's CUDA backend found no card, the solve runs on the CPU ( { err } )", RuntimeWarning, stacklevel = 3 )
        return
    raise RuntimeError( f"sdot: Jax could not open the CUDA card, and would solve on the CPU instead: { err }. Fix the card ( a driver "
                        "updated without a reboot? `nvidia-smi` ), or ask for the CPU ( LOOM_DEVICE=cpu or JAX_PLATFORMS=cpu )." )


def _after_kernel( settings ):
    """the kernel of the diagrams made AFTER the solve ( the derivatives, the groups' split ): the solve's, except a MIXED solve,
    whose outputs are the double kernel's -- on the CPU ( `sdotplan/Solve.h::solve_mixed` ) and on the card ( `gpu/Newton2D.cuh`,
    whose moments are the double kernel's once it switched ): the derivatives in double either way, like an `auto` solve"""
    if settings.precision == "mixed":
        return "FP64"
    return settings.kernel_dtype


class _Options( Aggregate ):
    """the solver settings, as `sdotplan/Solve.h` reads them"""
    mass_tol       : RealTensor
    mass_rtol      : RealTensor
    t_min          : RealTensor
    mult_ok        : RealTensor
    factor         : RealTensor
    beta0          : RealTensor
    mult_lim       : RealTensor
    confidence     : RealTensor
    conv_s0        : RealTensor
    conv_ratio     : RealTensor
    conv_min       : RealTensor
    conv_threshold : RealTensor
    residual_power : RealTensor
    lin_tol        : RealTensor
    residual_switch : RealTensor
    max_iter       : IntTensor
    max_backtracks : IntTensor
    lin            : IntTensor
    mg_agg         : IntTensor
    mg_recycle     : IntTensor
    mg_rebuild     : IntTensor
    mg_stop        : IntTensor
    mg_nu          : IntTensor
    step           : IntTensor
    residual       : IntTensor
    trace          : IntTensor
    continuation   : IntTensor
    cap0           : IntTensor
    agg_margin     : RealTensor
    agg_gap        : RealTensor
    agg_nb_dups    : IntTensor
    keep_start     : IntTensor
    surprise       : RealTensor
    spread_matrix  : IntTensor
    kernel_fp_size : CtShapeVar


#: the card solver's options, ONE real tensor ( `gpu/Newton2D.cuh::Opt`, same order )
_CARD_OPTIONS = [ "tol_abs", "tol_rel", "t_min", "mult_ok", "factor", "maxit", "max_backtracks", "step", "residual", "power", "switch",
                  "lin", "host_method", "lin_tol", "mg_agg", "mg_shift", "mg_recycle", "mg_rebuild", "mg_stop", "mg_nu", "mg_kcycle",
                  "lin_maxit", "trace", "mg_float", "mg_smoothed",
                  "continuation", "conv_threshold", "conv_s0", "conv_ratio", "conv_min", "conv_possible", "min_scale",
                  "img_x0", "img_y0", "img_hx", "img_hy", "img_nx", "img_ny", "agg_margin", "agg_gap", "agg_nb_dups", "sink", "sink_w",
                  "start_box", "start_lo0", "start_lo1", "start_lo2", "start_hi0", "start_hi1", "start_hi2", "lin_forcing",
                  "rings", "rings_r2auto", "mg_classical", "mg_center", "mg_watch", "surprise", "radial_eps" ]


def card_density_call( dens, d ):
    """= Internals

    how a handler of the card takes the density `dens` ( `PowerDiagram_Bsp._card_solve_density` ): `( C++ expression of the
    density, its tensors as kwargs of the call )` -- `DensityHost2D.cuh`"""
    import numpy as np
    def axis( m, name ):
        return Axis( ShapeVar( int( m ) ), name = name )
    if dens[ "kind" ] == "const":
        rho = dens[ "rho" ]                              # ( a number, or traced: read on the card )
        return "args.inputs.density", dict( density = RealTensor( np.float64( rho ) if isinstance( rho, ( int, float ) ) else rho ) )
    if dens[ "kind" ] == "image":
        nx, ny = int( dens[ "geom" ][ 4 ] ), int( dens[ "geom" ][ 5 ] )
        return "sdot::gpu2d::image_in( args.inputs.img_values )", dict( img_values = RealTensor[ axis( nx * ny, "num_card_pixel" ) ]( dens[ "values" ] ) )
    if dens[ "kind" ] == "image1":
        nx, ny = int( dens[ "geom" ][ 4 ] ), int( dens[ "geom" ][ 5 ] )
        nq = ( int( dens[ "geom" ][ 2 ] or 1 ) + 1 ) ** 2           # ( `geom[ 2 ]`: the degree, 1 to 3 )
        return "sdot::gpu2d::image1_in( args.inputs.img1_knots, args.inputs.img1_coeffs )", dict(
            img1_knots = RealTensor[ axis( nx + ny + 2, "num_card_knot" ) ]( dens[ "knots" ] ),
            img1_coeffs = RealTensor[ axis( nq * nx * ny, "num_card_coeff" ) ]( dens[ "coeffs" ] ) )
    if dens[ "kind" ] in ( "image3", "image3p1", "image3p2", "image3p3" ):
        # ( `DensityHost3D.cuh`: the values read in place, the knots in global coordinates, `( nx, ny, nz, blur )` )
        nx, ny, nz = dens[ "shape" ]
        deg = { "image3": 0, "image3p1": 1, "image3p2": 2, "image3p3": 3 }[ dens[ "kind" ] ]
        ax = [ axis( nx, "num_card_i3x" ), axis( ny, "num_card_i3y" ), axis( nz, "num_card_i3z" ) ] + ( [ axis( ( deg + 1 ) ** 3, "num_card_i3c" ) ] if deg else [] )
        return ( f"sdot::gpu2d::{ dens[ 'kind' ] + '_in' if deg else 'image3_in' }( args.inputs.i3_values, args.inputs.i3_knots, args.inputs.i3_geom )",
                 dict( i3_values = RealTensor[ tuple( ax ) ]( dens[ "values" ] ),
                       i3_knots = RealTensor[ axis( nx + ny + nz + 3, "num_card_i3k" ) ]( np.asarray( dens[ "knots" ], dtype = np.float64 ) ),
                       i3_geom = RealTensor[ axis( 4, "num_card_i3g" ) ]( np.asarray( [ nx, ny, nz, float( bool( dens.get( "blur" ) ) ) ], dtype = np.float64 ) ) ) )
    if dens[ "kind" ] in ( "codim", "codim3" ):
        # ( a `CodimMesh`: `DensityHostCodim2D.cuh` / `DensityHostCodim3D.cuh` -- its envelope as a mesh, the distances, M )
        ne, nn, nb = int( dens[ "tri" ].shape[ 0 ] ), int( dens[ "nodes" ].shape[ 0 ] ), int( dens[ "lo" ].shape[ 0 ] )
        me, mn, mb = int( dens[ "m_seg" ].shape[ 0 ] ), int( dens[ "m_nodes" ].shape[ 0 ] ), int( dens[ "m_lo" ].shape[ 0 ] )
        K = int( dens[ "m_seg" ].shape[ 1 ] )
        I = lambda *ax: IntTensor[ ax + ( dict( size = 32 ), ) ]
        return ( f"sdot::gpu2d::{ 'codim_in' if d == 2 else 'codim3_in' }( args.inputs.c_nodes, args.inputs.c_values, args.inputs.c_tri, args.inputs.c_grad, args.inputs.c_lo, "
                 "args.inputs.c_hi, args.inputs.c_links, args.inputs.c_dists, args.inputs.c_mnodes, args.inputs.c_mrho, args.inputs.c_mseg, "
                 "args.inputs.c_mlo, args.inputs.c_mhi, args.inputs.c_mlinks, args.inputs.c_geom )" ), dict(
            c_nodes = RealTensor[ axis( nn, "num_card_cnode" ), axis( d, "num_card_cdim" ) ]( dens[ "nodes" ] ),
            c_values = RealTensor[ axis( ne, "num_card_celem_v" ), axis( d + 1, "num_card_ccorner_v" ) ]( dens[ "values" ] ),
            c_tri = I( axis( ne, "num_card_celem" ), axis( d + 1, "num_card_ccorner" ) )( dens[ "tri" ] ),
            c_grad = RealTensor[ axis( ne, "num_card_celem_g" ), axis( d * ( d + 1 ), "num_card_cgrad" ) ]( dens[ "grad" ] ),
            c_lo = RealTensor[ axis( nb, "num_card_cbnode_l" ), axis( d, "num_card_cdim_l" ) ]( dens[ "lo" ] ),
            c_hi = RealTensor[ axis( nb, "num_card_cbnode_h" ), axis( d, "num_card_cdim_h" ) ]( dens[ "hi" ] ),
            c_links = I( axis( nb, "num_card_cbnode_k" ), axis( 4, "num_card_clink" ) )( dens[ "links" ] ),
            c_dists = RealTensor[ axis( ne, "num_card_celem_d" ), axis( d + 1, "num_card_ccorner_d" ) ]( dens[ "dists" ] ),
            c_mnodes = RealTensor[ axis( mn, "num_card_cmnode" ), axis( d, "num_card_cmdim" ) ]( dens[ "m_nodes" ] ),
            c_mrho = RealTensor[ axis( mn, "num_card_cmnode_r" ) ]( dens[ "m_rho" ] ),
            c_mseg = I( axis( me, "num_card_cmseg" ), axis( K, "num_card_cmvert" ) )( dens[ "m_seg" ] ),
            c_mlo = RealTensor[ axis( mb, "num_card_cmbnode_l" ), axis( d, "num_card_cmdim_l" ) ]( dens[ "m_lo" ] ),
            c_mhi = RealTensor[ axis( mb, "num_card_cmbnode_h" ), axis( d, "num_card_cmdim_h" ) ]( dens[ "m_hi" ] ),
            c_mlinks = I( axis( mb, "num_card_cmbnode_k" ), axis( 4, "num_card_cmlink" ) )( dens[ "m_links" ] ),
            c_geom = RealTensor[ axis( 4, "num_card_cgeom" ) ]( np.asarray( dens[ "c_geom" ], dtype = np.float64 ) ) )
    if dens[ "kind" ] == "mesh":
        # ( 2D: triangles, `Density2D.cuh::DensMesh`; 3D: tetrahedra, `Density3D.cuh::DensMesh3` )
        ne, nn, nb = int( dens[ "tri" ].shape[ 0 ] ), int( dens[ "nodes" ].shape[ 0 ] ), int( dens[ "lo" ].shape[ 0 ] )
        expr = ( f"sdot::gpu2d::{ 'mesh_in' if d == 2 else 'mesh3_in' }( args.inputs.m_nodes, args.inputs.m_values, args.inputs.m_tri, "
                 "args.inputs.m_grad, args.inputs.m_lo, args.inputs.m_hi, args.inputs.m_links, args.inputs.m_env )" )
        return expr, dict(
            m_nodes = RealTensor[ axis( nn, "num_card_mnode" ), axis( d, "num_card_mdim" ) ]( dens[ "nodes" ] ),
            m_values = RealTensor[ axis( ne, "num_card_melem_v" ), axis( d + 1, "num_card_mcorner_v" ) ]( dens[ "values" ] ),   # ( DG1 )
            m_tri = IntTensor[ axis( ne, "num_card_melem" ), axis( d + 1, "num_card_mcorner" ), dict( size = 32 ) ]( dens[ "tri" ] ),
            m_grad = RealTensor[ axis( ne, "num_card_melem_g" ), axis( d * ( d + 1 ), "num_card_mgrad" ) ]( dens[ "grad" ] ),
            m_lo = RealTensor[ axis( nb, "num_card_mbnode_l" ), axis( d, "num_card_mdim_l" ) ]( dens[ "lo" ] ),
            m_hi = RealTensor[ axis( nb, "num_card_mbnode_h" ), axis( d, "num_card_mdim_h" ) ]( dens[ "hi" ] ),
            m_links = IntTensor[ axis( nb, "num_card_mbnode_k" ), axis( 4, "num_card_mlink" ), dict( size = 32 ) ]( dens[ "links" ] ),
            m_env = RealTensor[ axis( int( dens[ "env" ].shape[ 0 ] ), "num_card_menv" ) ]( dens[ "env" ] ) )   # ( `MeshEnvelope` )
    # ( 2D: `Density2D.cuh::DensGauss`; 3D: `Density3D.cuh::DensGauss3` )
    ng = int( dens[ "sigma" ].shape[ 0 ] )
    return f"sdot::gpu2d::{ 'gauss_in' if d == 2 else 'gauss3_in' }( args.inputs.g_pos, args.inputs.g_sigma, args.inputs.g_mass )", dict(
        g_pos = RealTensor[ axis( ng, "num_card_gauss" ), axis( d, "num_card_gdim" ) ]( dens[ "pos" ] ),
        g_sigma = RealTensor[ axis( ng, "num_card_gauss_s" ) ]( dens[ "sigma" ] ),
        g_mass = RealTensor[ axis( ng, "num_card_gauss_m" ) ]( dens[ "mass" ] ) )


_CARD_SOLVE_UNITS = {}


def _card_cpp_type( t ):
    """= Internals

    the C++ element type and the rank of the loom tensor `t` ( a density's, `card_density_call` ): what its `CView` is in the
    heavy unit"""
    raw = getattr( t, "raw", t )
    dtype = getattr( raw, "dtype", np.float64 )
    try:
        name = np.dtype( dtype ).name
    except TypeError:                                  # a torch dtype: `torch.float64`
        name = str( dtype ).rsplit( ".", 1 )[ -1 ]
    rank = int( getattr( raw, "ndim", np.ndim( raw ) ) )
    cpp = { "float64": "double", "float32": "float", "int32": "std::int32_t", "int64": "std::int64_t" }.get( name )
    if cpp is None:
        raise TypeError( f"the card's solve does not take a density tensor of { name }" )
    return cpp, rank


def _card_solve_unit( d, kind, variant, dens_expr, dens_args ):
    """= Internals

    THE HEAVY UNIT OF THE CARD'S SOLVE ( `gpu/CardSolveArgs.h` ): `gpu/Newton2D.cuh::solve< variant >` instantiated once on the
    call-independent types of `CardSolveArgs< d >` and the density `kind` ( its tensors as `CView`s of their element types ), as a
    unit of its own ( `loom.FfiModule`: named by its text, compiled once per compiler, linked by every call of that dimension,
    density and precision ). Returns `( module, symbol, light expression of its density struct )`."""
    import hashlib
    import re
    fields = [ ( name, *_card_cpp_type( t ) ) for name, t in dens_args.items() ]
    key = f"{ d }|{ kind }|{ variant }|{ fields }|{ dens_expr }"
    hit = _CARD_SOLVE_UNITS.get( key )
    if hit is not None:
        return hit
    prec = "mixed" if variant.count( "Variant<" ) > 1 else "f32" if "Variant<float" in variant else "f64"
    sym = f"sdot_card_solve_{ d }d_{ kind }_{ prec }_{ hashlib.sha256( key.encode() ).hexdigest()[ :8 ] }"
    decl = "".join( f"    CView<{ c }, { r }> { name };\n" for name, c, r in fields )
    header = ( "namespace sdot::gpu2d {\n"
               f"struct { sym }_dens {{\n{ decl }}};\n"
               f"LOOM_EXPORT void { sym }( const CudaQueue &queue, const CardSolveArgs<{ d }> &a, const { sym }_dens &dn );\n"
               "}\n" )
    heavy_dens = re.sub( r"\bargs\.inputs\.(\w+)", r"dn.\1", dens_expr )
    source = ( "// the context a generated body gives the headers it includes ( `loom/drivers/FfiSource.py` )\n"
               "#define SDOT_QUEUE CudaQueue\n"
               "namespace sdot { using Queue = SDOT_QUEUE; }\n"
               "#include <loom/support/algorithms/CartesianIndices.h>\n"
               "#include <loom/support/kernels/run_parallel.h>\n"
               "#include <loom/support/containers/NoneTensor.h>\n"
               "#include <loom/support/containers/ZeroTensor.h>\n"
               "#include <loom/support/containers/FillTensor.h>\n"
               "#include <loom/support/containers/ScalarValue.h>\n"
               "using namespace sdot;\n"
               "#include \"sdot/gpu/Newton2D.cuh\"\n"
               "namespace sdot::gpu2d {\n"
               f"void { sym }( const CudaQueue &queue, const CardSolveArgs<{ d }> &a, const { sym }_dens &dn ) {{\n"
               f"    solve<{ variant }>( queue, a.pd, a.nu, a.w0, a.dups, a.options, a.weights, a.hist, a.stats, a.masses, a.bary, a.cost,\n"
               "        a.clusters, a.sorted_weights_out, a.node_wa_out, a.node_wb_out, a.work, a.errors, *a.allocator,\n"
               f"        { heavy_dens }, a.max_vertices, a.overflow_warps, a.group_v_out, a.group_agg_v_out );\n"
               "}\n"
               "}\n" )
    module = loom.FfiModule( f"sdot_card_solve_{ d }d_{ kind }_{ prec }", header = header, source = source,
                             includes = [ "sdot/gpu/CardSolveArgs.h" ], needs = [ ( "sdot/sdotplan/Linear.cpp", {} ) ], suffix = ".cu" )
    light_dens = ( f"sdot::gpu2d::{ sym }_dens dn{{ "
                   + ", ".join( f"sdot::gpu2d::cview<{ c }>( args.inputs.{ name } )" for name, c, r in fields ) + " };" )
    _CARD_SOLVE_UNITS[ key ] = res = ( module, sym, light_dens )
    return res


def _card_linear_solves( row, col, val, dia, rhs, method = "mg", tol = 1e-6, smoothed = None, precision = "float", recycle = 2, rebuild = 1,
                         kcycle = -1, nu = 0 ):
    """THE CARD'S LINEAR SOLVER ALONE ( a test hook, `gpu/Newton2D.cuh::linear_solves` ): the systems `L d_j = rhs[ j ]` ( each
    `rhs[ j ]` of zero sum ) with ONE laplacian `L` given as the CSR of `Laplacian2D.cuh` ( `row`, `col`, `val > 0` the
    off-diagonals, `dia` ), solved in sequence by ONE solver, as along a Newton solve ( the recycled start: `recycle`
    solutions; a hierarchy every `rebuild` solves ). `method`: `"mg"` or `"cg"`; `smoothed`: the levels of the smoothed
    aggregation ( `None`: the default ); `precision`: of the multigrid's levels. Returns `( d, its )`: the solutions ( zero
    mean, `k x n` ) and the iterations of each solve ( -1: failed )."""
    import numpy as np
    rhs = np.atleast_2d( np.asarray( rhs, dtype = np.float64 ) )
    k, n = rhs.shape
    row = np.asarray( row, dtype = np.int64 ).reshape( -1 )[ :n + 1 ]
    nnz = int( row[ n ] )
    opts = [ n, k, 0 if method == "cg" else 1, tol, -1 if smoothed is None else smoothed, int( precision == "float" ), recycle, rebuild, kcycle, nu ]
    def axis( m, name ):
        return Axis( ShapeVar( int( m ) ), name = name )
    solution = RealTensor[ axis( k * n, "num_lin_all" ) ]()
    iterations = RealTensor[ axis( k, "num_lin_rhs" ) ]()
    loom.ffi_call(
        "sdotplan_card_linear_2d",
        FfiCode.inline( "sdot::gpu2d::linear_solves( queue, args.inputs.row, args.inputs.col, args.inputs.val, args.inputs.dia, args.inputs.rhs, "
                        "args.inputs.options, args.outputs.solution, args.outputs.iterations, args.allocator );",
                        includes = [ "sdot/gpu/Newton2D.cuh" ], sources = [ "sdot/sdotplan/Linear.cpp" ], externals = [ "eigen" ], allocator = True ),
        row = IntTensor[ axis( n + 1, "num_lin_row" ), dict( size = 64 ) ]( row ),
        col = IntTensor[ axis( max( nnz, 1 ), "num_lin_nnz" ), dict( size = 64 ) ]( np.asarray( col, dtype = np.int64 ).reshape( -1 )[ :max( nnz, 1 ) ] ),
        val = RealTensor[ axis( max( nnz, 1 ), "num_lin_val" ) ]( np.asarray( val, dtype = np.float64 ).reshape( -1 )[ :max( nnz, 1 ) ] ),
        dia = RealTensor[ axis( n, "num_lin_dia" ) ]( np.asarray( dia, dtype = np.float64 ).reshape( -1 )[ :n ] ),
        rhs = RealTensor[ axis( k * n, "num_lin_b" ) ]( rhs.reshape( -1 ) ),
        options = RealTensor[ axis( len( opts ), "num_lin_opt" ) ]( np.asarray( opts, dtype = np.float64 ) ),
        solution = loom.out( solution ),               # ( not `d`: a name loom's generated templates use )
        iterations = loom.out( iterations ),
    )
    from loom.tensor.host import to_host
    return to_host( solution.raw ).reshape( k, n ), to_host( iterations.raw ).reshape( -1 ).astype( int )


#: the precision of the card multigrid's levels by default ( the outer flexible CG is in double either way ): float, the
#: same iteration counts as double and 1.15-1.4x faster ( `calibration_lmo_today.md`, GPU step 5 )
_CARD_MG_PRECISION = "float"
#: the card multigrid's aggregates ( seeds per packet of tree ranks ) and Chebyshev degree, per dimension, when the tuning
#: does not say: 2D `calibration_lmo_today.md` ( GPU step 5 ), 3D `calibration_n22.md` ( 3D step 2 )
_CARD_MG_PACK = { 2: 4, 3: 8 }
_CARD_MG_NU = { 2: 1, 3: 1 }


def card_facet_capacity( nb_seeds, dim = 2 ):
    """the first guess of the upper facets of a diagram: in 2D a planar graph, at most `3 n - 6` edges, and a margin for the
    slivers of a float topology; in 3D no bound, 7.8 per seed on a uniform cloud ( 15.5 neighbours ), FACET_RATIO_3D with
    room for the denser clouds. Eagerly loom grows it if a diagram wants more; under a `jit` that is an error, hence the room"""
    if int( dim ) == 3:
        return int( _FACET_RATIO_3D * int( nb_seeds ) ) + 1024
    return 3 * int( nb_seeds ) + 512


#: the upper facets per seed the card's 3D solve makes room for ( `card_facet_capacity` ): measured 7.8 on uniform clouds,
#: 8.5 on the planes ( `calibration_n22.md`, 3D step 2 )
_FACET_RATIO_3D = 10.0


class _CardSolveWork( Aggregate ):
    """what the card's solve writes besides its results: the capacity that a diagram may ask loom to grow ( `nb_facets`:
    the upper facets of a diagram; the cells' fourth pass has a fixed budget, `PowerDiagram_Bsp.card_overflow_warps_for` )"""
    nb_facets : ShapeVar


class _History( Aggregate ):
    """one ACCEPTED step per row ( `step = 0`: the start ), and the weights of each step if they
    were requested ( `weights`, otherwise `Unbound` -- a `[ step, n ]` array that is not always wanted )"""
    rows      : RealTensor[ "num_step", "num_hist" ]
    weights   : RealTensor[ "num_step", "num_point" ]
    num_step  : Axis[ "nb_steps" ]
    num_hist  : Axis[ "nb_hist" ]
    num_point : Axis[ "nb_points" ]
    nb_steps  : ShapeVar
    nb_hist   : ShapeVar
    nb_points : ShapeVar


class SdotPlanNd( Displayable ):
    """A transport plan in 2D and more, from `plan`, `ot_solve` or `OtProblem.solve`.

    Each dirac receives a cell of the power diagram of `weights`, whose mass under the target density is the mass of the
    dirac: the plan sends each cell onto its dirac. `cost` is `W_2^2`, `barycenters` the barycenter of each cell,
    `cell_masses` their masses. `converged` and `stats` say how the solve went.

    = Internals

    see the module docstring"""

    # -- how to get one -----------------------------------------------------------------------

    @classmethod
    def _solve( cls, problem, settings, verbose, warm = None ):
        """THE path: `OtProblem.solve()` and only it goes through here. `warm` is the last SOLUTION
        the problem returned -- the start when the settings do not impose one ( see
        `_start_from_plan` ).

        The solve runs on the driver of its distributions, as their calls do ( `loom.ffi_call` ): Jax tracers in a Torch
        process are solved by Jax, on its own device -- what is decided here from `loom.resolved_device()` ( the card's solver
        and tree, or the CPU's ) follows them, not the default framework's card. The SOURCE decides ( its positions and masses ):
        a target is data, converted when it is another framework's -- and the detached solve of a derivative, whose positions are
        Jax arrays beside a target Torch built, stays on Jax."""
        grid_note = None
        if _grid_source( problem.source ) is not None and not _grid_path( problem ) and _card_grid( problem, settings ) is None:
            # ( a grid the grid's diagram cannot take: its positions, made here -- and said, `stats[ "grid_fallback" ]` )
            grid_note = f"the diracs of the grid solved as positions by the generic solver: { _grid_path_refusal( problem ) or 'no dedicated solver on this device' }"
            if verbose:
                print( f"  { grid_note }" )
            problem = _on_positions( problem )
        plan = cls._solve_on_driver( problem, settings, verbose, warm )
        if grid_note is not None and hasattr( plan, "stats" ):
            plan.stats.setdefault( "grid_fallback", grid_note )
        return plan

    @classmethod
    def _solve_on_driver( cls, problem, settings, verbose, warm ):
        """`_solve`, on the driver of the problem's distributions"""
        from loom.calls import _scan
        from loom.drivers import framework_defaults
        from loom.drivers.promotion import promote
        default = framework_defaults.framework_name()
        tracing, plain = set(), set()
        _scan( problem.source, tracing, plain, set() )
        if not tracing and _grid_source( problem.source ) is None:
            # ( nothing traces: the positions' -- the masses may be the default's, from numpy )
            plain = set()
            _scan( problem.source.positions, tracing, plain, set() )
        framework = promote( tracing, plain, default )
        if framework is None:
            return cls._solve_here( problem, settings, verbose, warm )
        with framework_defaults.using( framework ):
            return cls._solve_here( problem, settings, verbose, warm )

    @classmethod
    def _solve_here( cls, problem, settings, verbose, warm = None ):
        """`_solve`, on the driver in force"""
        if not getattr( problem, "_is_detached", False ) and cls._wants_derivatives( problem, settings ):
            # THE SOLVE IS NOT DIFFERENTIATED: it runs on detached inputs, and its outputs get their derivative from the implicit
            # function theorem ( `_attach_derivatives` )
            plan = cls._solve( problem._detached(), settings, verbose, warm )
            solved = { name: getattr( plan, name ) for name in _DERIVED }
            moved, shift = _origin_as_shift( problem )
            plan._attach_derivatives( moved, settings )
            if shift is not None:
                plan._map_output( "barycenters", lambda b: RealTensor[ plan._pd.num_point, plan._pd.dim ]( b.raw + shift[ None, : ] ) )
            # THE VALUES ARE THE SOLVER'S, to the bit: what is attached carries the derivative ( its value differs by the rounding of
            # its own diagrams -- a `jit` that nobody differentiates must give what the eager solve gives )
            ops = loom.ops()
            for name, value in solved.items():
                plan._map_output( name, lambda a, value = value: type( value )( value.raw + ( a.raw - ops.stop_gradient( a.raw ) ), axes = value.axes ) )
            return plan
        self = cls.__new__( cls )
        self._build( problem, settings, verbose, warm )
        self._check_converged( settings )
        return self

    @staticmethod
    def _wants_derivatives( problem, settings ):
        """`differentiable = "auto"`: when one of the inputs is traced"""
        flag = getattr( settings, "differentiable", "auto" )
        if flag != "auto":
            return bool( flag )
        return _traced( problem.source ) or _traced( problem.target )

    def __init__( self, src_dist, dst_dist, verbose = False, **kwargs ):
        """DEPRECATED -- `OtProblem( src_dist, dst_dist ).solve( Iterative( ... ) )`.

        There is now a single entry point: a problem is posed ( `OtProblem` ), then a solution is
        requested from it. This constructor translates the old arguments and will be removed."""
        warnings.warn( "SdotPlanNd( src, dst, ... ) is deprecated: pose the problem then "
                       "solve it -- OtProblem( src, dst ).solve( Iterative( ... ) ). See the "
                       "docstring of `OtProblem`.", DeprecationWarning, stacklevel = 2 )
        from .OtProblem import Iterative, OtProblem, Tuning

        kw = dict( kwargs )
        if "kernel_dtype" in kw:
            kd = kw.pop( "kernel_dtype" )
            kw[ "precision" ] = { None: "auto", "FP64": "fp64", "FP32": "fp32" }.get( kd, kd )
        if "mass_tol" in kw:
            kw[ "tol" ] = kw.pop( "mass_tol" )
        tuning = Tuning( **{ k: kw.pop( k ) for k in _DEPRECATED_TO_TUNING if k in kw } )
        self._build( OtProblem( src_dist, dst_dist ), Iterative( tuning = tuning, **kw ), verbose )

    # -- what the call does -------------------------------------------------------------------

    def potential_integrals( self ):
        """per Bernstein coefficient of the target ( an `Image` ), the integral against its basis function of the Kantorovich
        potential `|x - p_i|^2 - w_i`, at the weights of the plan ( `PowerDiagram.potential_integrals` ): the derivative of the cost
        with respect to the image's values, for an image of fixed mass. From the solve itself when it was asked
        ( `Iterative( potential_integrals = True )`, a dedicated 2D grid solver on an `Image( degree = 1 )` ), else one more diagram"""
        if self._potentials is not None:
            return self._potentials
        return self.power_diagram().potential_integrals()

    def _build( self, problem, settings, verbose, warm = None ):
        self._potentials = None
        # two solvers: the CPU's ( `sdotplan/Solve.h`, host code on the CPU queue ) and, on a CUDA device, the card's
        # ( `gpu/Newton2D.cuh`: 2D or 3D, a box -- see `_build_card` ); any other device is refused
        on_card = bool( getattr( loom.resolved_device(), "is_cuda_gpu", False ) )
        if not on_card:
            _refuse_a_lost_card()
        if not loom.resolved_device().is_cpu and not on_card:
            raise NotImplementedError( f"SdotPlanNd: no solver for the device { loom.resolved_device() } ( the CPU, or a CUDA card in 2D and 3D )" )
        tun = settings.tuning
        #: the problem this is the solution of, as it is now
        self.problem = problem._snapshot()
        src_dist, dst_dist = problem.source, problem.target
        d = problem.nb_dims

        # the domain: the support of the density, which must bound it ( raises otherwise ).
        # `PowerDiagram` adds it itself from the distribution -- we ASK for it here so that the
        # refusal is reported before anything has been allocated.
        problem.domain

        # the limits-based step only exists in 2D ( `sdotplan/Bounds.h` ); elsewhere, trials. Not with a periodicity: the limits
        # rebuild the cells from the neighbours of the laplacian, which forgets through which image they are neighbours
        periodicity = _periodicity_of( problem )
        # A RADIAL integrand ( `OtProblem( radial_func = ... )` ): the masses are the diracs', the target's density a factor
        self._radial = getattr( problem, "radial_func", None )
        # PARTIAL transport ( the source is lighter than the target ): a sink, which takes what the cells' balls leave
        self._sink = _sink_of( problem ) if self._radial is None else None
        # GROUPS ( `duplicates = "split"`, `sdotplan/Groups.h` ): the tree of aggregates, found once, here, on readable positions -- the
        # Newton of the CPU and of the card ( `gpu/CardGroups.cuh` ) then runs on all the weights of that geometry. With a periodicity,
        # the tree of the FOLDED seeds ( their images are ordinary seeds for the members ); a cluster that the folding cuts in two
        # keeps the aggregation ( `_groups_for` ). `step = "limits"` and a radial integrand keep the aggregation, then `_split_groups`
        self._solver_groups = None
        self._group_note = None
        # THE SEEDS OF A GRID ( `SumOfDiracsOnAGrid` ): no positions, `PowerDiagram_Grid` -- no groups ( a grid has neither
        # duplicates nor separations of scales ), and the step by trials ( the limits' cells walk a tree, `sdotplan/Bounds.h` )
        grid = _grid_source( src_dist )
        pos_given = None if grid is not None else getattr( src_dist.positions, "raw", src_dist.positions )
        # ( the limits' cells, `sdotplan/Bounds.h`, do not know the groups: an explicit `step = "limits"` takes that path too )
        if ( grid is None and getattr( settings, "duplicates", "split" ) == "split" and settings.aggregate
             and tun.step != "limits" and not loom.is_traced( pos_given ) ):
            self._solver_groups = self._groups_for( problem, settings, warm, periodicity )
        if self._radial is not None:
            if on_card and d != 2:
                raise NotImplementedError( "radial_func on the card: 2D only for now ( `gpu/Cell2D.cuh::finish_radial`; 3D: the CPU, "
                                           "`JAX_PLATFORMS=cpu`, `LOOM_DEVICE=cpu` )" )
            if periodicity is not None:
                raise NotImplementedError( "radial_func with a periodicity: not written yet" )
            self._solver_groups = None                   # ( the tree of aggregates does not know the radial factor )
        # THE STEP ( `sdotplan/NewtonRules.h::StepKind` ), measured ( `exp_bilan_step_cases.py`, `exp_walk_fallbacks_n14.py`, node14 ). On the CPU:
        #   - `optimal` everywhere, the robust rule ( Hugo, 2026-12-02 ): on contrasted 2D images `limits` spends 64-82 % of the solve in
        #     its limits ( 1e5, 64 threads: bumps 75.8 -> 12.7 s, ridge 46.3 -> 7.3 s; 1e6: 1216 -> 510 s, 1557 -> 489 s ) and fails on
        #     `spike` 1e5 where `optimal` converges in 3 s; on easy 2D clouds `limits` stays up to ~1.5x faster ( lines 1e6 4.1 against
        #     6.0 s ): an explicit `step = "limits"` keeps it ( 2D, without a sink, a periodicity or groups );
        #   - `optimal` ( `alpha*` up front when the solve is stuck, then the search instead of the halving ): with a sink
        #     ( 2D: 23 diagrams instead of 40, 3D: 16 instead of 21 ), in 3D ( crushed cells: 8 instead of 20 ), the search alone with
        #     a periodicity or a radial integrand ( `alpha*` needs the cells along the direction, `Bounds.h::BoundsForward` ); with
        #     the groups too ( `alpha*` on the cells out of the aggregates, the members' crossings from their masses, `sdotplan/Newton.h`:
        #     lines 1e6, node14 64 threads, 35 -> 18 diagrams, 10.3 -> 9.6 s; gauss 496 -> 192, 141 -> 104 s );
        #   - the diracs of a grid: their own solvers' step ( `grid/GridSteps.h::GridStep`, `_GRID_AUTO_STEP` ).
        # The card's generic solver: the same rule ( `gpu/Newton2D.cuh`, `search` and `optimal` there since 2026-12-01 )
        # The dedicated grid solvers ( `grid/GridSteps.h::GridStep`, the same kinds on their cells ): GRID_AUTO_STEP ( measured,
        # `fix-grid-steps.md` ); every kind is available there
        if grid is not None:
            self._grid_step = _GRID_AUTO_STEP[ "card" if on_card else "cpu" ] if tun.step == "auto" else tun.step
            if self._grid_step not in _STEP:
                raise ValueError( f"unknown step: { tun.step !r } ( 'auto', 'trials', 'limits', 'search' or 'optimal' )" )
        # The card ( `gpu/Newton2D.cuh` ): `limits` in plain 2D ( explicit `optimal` takes as many diagrams there but builds the groups,
        # slower ), `optimal` elsewhere ( `alpha*` there in 2D without a sink nor a periodicity, the search everywhere: 3D blobs 25 -> 16
        # diagrams, gaussians 28 -> 19, `fix-grid-steps.md` )
        plain_2d = d == 2 and periodicity is None and self._sink is None and self._radial is None and self._solver_groups is None
        step = { "auto": "trials" if grid is not None else "limits" if plain_2d and on_card else "optimal" }.get( tun.step, tun.step )
        if grid is not None:                             # ( the generic solver's checks below are not the grid's )
            step = "trials"
        if step == "limits" and periodicity is not None:
            raise ValueError( "step = 'limits' is not available with a periodicity: 'trials' or 'auto'" )
        if step == "limits" and self._sink is not None:
            raise ValueError( "step = 'limits' is not available for a partial transport: 'trials' or 'auto'" )
        if step == "limits" and self._radial is not None:
            raise ValueError( "step = 'limits' is not available with a radial integrand: 'trials' or 'auto'" )

        if step == "limits" and d != 2:
            raise ValueError( "step = 'limits': 2D only, on the CPU as on the card ( the area polynomials along the direction, "
                              "`sdotplan/Bounds.h`, `gpu/Newton2D.cuh`; in 3D: 'trials' or 'auto' )" )
        if step not in _STEP:
            raise ValueError( f"unknown step: { tun.step !r } ( 'auto', 'trials', 'limits', 'search' or 'optimal' )" )
        if tun.residual not in _RESIDUAL:
            raise ValueError( f"unknown residual: { tun.residual !r } ( { ', '.join( _RESIDUAL ) } )" )
        if tun.linear_solver not in _LIN:
            raise ValueError( f"unknown linear_solver: { tun.linear_solver !r } ( { ', '.join( _LIN ) } )" )

        # THE START. Three sources, in this order: the given plan, the given bare weights, the last
        # plan of the problem. `_start_from_plan` says what it could draw from it, and
        # `stats[ "warm_start" ]` reports it -- a silently discarded warm start is exactly what loses
        # an afternoon.
        plan = settings.ot_plan if settings.ot_plan is not None else warm
        impose = settings.ot_plan is not None
        if settings.weights0 is not None:
            w0_given, self._warm_start = settings.weights0, "weights0"
        elif plan is not None:
            w0_given, self._warm_start = self._start_from_plan( plan, src_dist, impose )
        else:
            w0_given, self._warm_start = None, "none"

        # THE DIRACS OF A GRID, the dedicated solver ( `grid/GridNewton2D.h` ) when it applies -- on the card, its port
        # ( `gpu/GridNewton2D.cuh` )
        if grid is not None and on_card:
            dedicated = _card_grid( problem, settings )
            if dedicated is not None:
                self._build_grid_card( problem, settings, dedicated, w0_given, verbose )
                return self._after_grid( problem, settings, verbose, warm )
        if grid is not None:
            refusals = []
            dedicated = _dedicated_grid( src_dist, dst_dist, tun, refusals )
            if dedicated is None and refusals:
                # ( the grid's diagram, with the generic solver: said, `stats[ "grid_fallback" ]` once the stats are read )
                self._grid_note = f"the dedicated grid solver declined ( { refusals[ 0 ] } ): the generic solver on the grid's diagram"
                if verbose:
                    print( f"  { self._grid_note }" )
            if dedicated is not None and dedicated.get( "dims" ) == 3:
                return self._build_grid3( problem, settings, dedicated, w0_given )
            if dedicated is not None:
                self._build_grid( problem, settings, dedicated, w0_given )
                return self._after_grid( problem, settings, verbose, warm )

        # THE diagram, built once on the positions ( see the module docstring ); the weights it
        # carries at a given moment are the last ones set
        # Under a trace ( `jax.jit` ) the weights may be tracers, and a diagram with traced weights falls back on the
        # plain storage. The zeros of a cold start are made on the host ( a constant ); given traced weights, the TREE is
        # built on the positions alone ( it only depends on them ) and the weights enter its majorants ( a kernel ). On the
        # card, see below.
        # ON THE CARD, what the solve will take from the card, checked before anything is launched ( `CardMemory.py` )
        self._card_mg_recycle = None
        if on_card and d in ( 2, 3 ):
            traced = any( loom.is_traced( getattr( x, "raw", x ) ) for x in ( src_dist.positions, src_dist.weights )
                          if getattr( x, "is_defined", True ) )
            self._card_mg_recycle = self._check_card_memory( int( src_dist.nb_diracs.value ), settings, jitted = traced, dim = d )

        # ( the neighbour memory: 0 in 2D and 3D in the solver, where the rings certificate makes it worth ~6 % of peak RAM for 1 to
        #   10 % of the 3D diagrams; a lone `PowerDiagram` keeps 32 in 3D, `PowerDiagram._default_memory` )
        accelerator = src_dist.grid if grid is not None else tun.accelerator
        pos_raw = None if grid is not None else getattr( src_dist.positions, "raw", src_dist.positions )
        import numpy as np
        w_start = np.zeros( int( src_dist.nb_diracs.value ) ) if w0_given is None else w0_given
        from .AaBsp import AaBsp, builds_on_card
        if periodicity is not None and accelerator is None:
            # the tree is that of the FOLDED seeds ( the diagram folds them the same way: `periodicity.setup_for` )
            from .periodicity import setup_for
            together = None if self._solver_groups is None else self._solver_groups.rep      # ( a group folded in one piece )
            pos_raw = setup_for( pos_raw, dst_dist.periodic_support(), periodicity, together )[ 1 ]
        if grid is not None:
            pass
        elif accelerator is None and on_card and builds_on_card( pos_raw ) and self._solver_groups is not None:
            # GROUPS: the positions are readable ( the tree of aggregates was read from them ) and the groups need the tree's
            # order on the host ( `PowerDiagram_Bsp._stored_group_members` ): the card's tree built as a CONSTANT of a trace
            with loom.concrete_eval():
                accelerator = AaBsp( pos_raw )
                if w0_given is None:
                    accelerator.set_zero_weight_majorants()
            accelerator._majorant_weights = w_start
        elif accelerator is None and on_card and builds_on_card( pos_raw ):
            # ON THE CARD the tree is built by the card ( `gpu/Bsp2D.cuh`, one call ), HERE, outside the `concrete_eval`
            # below: under a `jit` it is then a part of the jitted program -- built at every call, from traced positions as
            # well as from constant ones -- and not a constant computed while tracing. The majorants of a cold start ( zero
            # weights ) are zero: no call for them
            if w0_given is None:
                accelerator = AaBsp( pos_raw )
                accelerator.set_zero_weight_majorants()
            else:
                accelerator = AaBsp( pos_raw, getattr( w_start, "raw", w_start ) )
            accelerator._majorant_weights = w_start
        elif w0_given is not None and accelerator is None and not loom.is_traced( pos_raw ) \
                and loom.is_traced( getattr( w0_given, "raw", w0_given ) ):
            accelerator = AaBsp( pos_raw )
        # ( and what is concrete is EVALUATED under the trace: the domain, the tree, the density's values stay readable )
        with loom.concrete_eval():
            self._pd = PowerDiagram( None if grid is not None else src_dist.positions, w_start,
                                     accelerator = accelerator, kernel_dtype = settings.kernel_dtype,
                                     distribution = dst_dist, memory = tun.memory if tun.memory is not None else ( 0 if d <= 3 else None ),
                                     scratch_capacity = tun.scratch_capacity, periodicity = periodicity, sink_weight = self._sink, radial_func = self._radial,
                                     groups = self._solver_groups )
        pd = self._pd
        n = int( pd.nb_points.value )

        #: the target masses, indexed like the cells
        self._masses = RealTensor[ pd.num_point ]( src_dist.weights.raw )
        # THE AGGREGATION ( `sdotplan/Aggregation.h` ): its margin, and the exact duplicates, found here
        self._aggregation_inputs( pos_raw, settings, n )

        if on_card:
            return self._build_card( pd, settings, step, verbose, self._start_box( dst_dist, d ) )

        options = _Options(
            mass_tol = float( settings.tol ), mass_rtol = float( tun.mass_rtol ), t_min = float( tun.t_min ),
            mult_ok = float( tun.restart_factor ), factor = 0.9, beta0 = 0.25, mult_lim = 2.0, confidence = 0.0,
            conv_s0 = float( tun.conv_start or 0.0 ), conv_ratio = float( tun.conv_ratio ),
            conv_min = float( tun.conv_min or 0.0 ), conv_threshold = float( tun.conv_threshold ),
            residual_power = float( tun.residual_power ), lin_tol = float( tun.linear_tol or 0.0 ), residual_switch = float( tun.residual_switch ),
            max_iter = int( settings.max_iter ), max_backtracks = int( tun.max_backtracks ), lin = _LIN[ tun.linear_solver ],
            mg_agg = -1 if getattr( tun, "mg_agg", None ) is None else int( tun.mg_agg ), mg_recycle = -1 if tun.mg_recycle is None else int( tun.mg_recycle ), mg_rebuild = int( tun.mg_rebuild or 0 ), mg_stop = int( tun.mg_stop or 0 ), mg_nu = int( tun.mg_nu or 0 ),
            step = _STEP[ step ], residual = _RESIDUAL[ tun.residual ], trace = int( bool( verbose ) ), continuation = _CONTINUATION[ settings.continuation ],
            cap0 = int( pd._scratch_capacity ),
            agg_margin = self._agg_margin, agg_gap = self._agg_gap, agg_nb_dups = self._agg_nb_dups, keep_start = int( bool( getattr( tun, "keep_start", False ) ) ),
            surprise = float( getattr( tun, "surprise", 0.5 ) ), spread_matrix = _SPREAD[ getattr( tun, "spread_matrix", False ) ],
            kernel_fp_size = fp_size( pd.kernel_dtype ),
        )

        weights = RealTensor[ pd.num_point ]()
        history = _History( nb_hist = len( _HISTORY ), nb_points = n )
        # THE AXES ARE THOSE OF THE DIAGRAM, and it is the one thing not to miss here: a `num_point`
        # axis built separately carries the same NAME without being the same, and
        # `cell_masses * ( positions - barycenters )` then becomes an outer product `[ n, n, d, d ]`
        # instead of the gradient. They are therefore declared from `pd`.
        cell_masses = RealTensor[ pd.num_point ]()
        barycenters = RealTensor[ pd.num_point, pd.dim ]()
        cost        = RealTensor()
        clusters    = IntTensor[ pd.num_point ]()
        stats = RealTensor[ Axis( ShapeVar( len( _STATS ) ), name = "num_stat" ) ]()
        # ( with groups: the outer weights -- the solver takes the virtual ones from the diagram )
        w0 = RealTensor[ pd.num_point ]( pd.weights.raw )

        dom = pd._domain_cell()
        dist_expr, _, dist_kwargs = pd._dist_for()
        pd_expr, pd_kwargs, pd_produced = pd._solver_weights_call()
        # MIXED ( `precision = "mixed"` ): the float kernel, then the double one from where `NewtonRules.h::MixedRule` says
        # ( `sdotplan/Solve.h::solve_mixed`, the card's rules ): the domain in both floats
        mixed = settings.precision == "mixed"
        mixed_kwargs = dict( dom_cell_d = pd._domain_cell( "FP64" ) ) if mixed else {}
        solve_call = ( "sdotplan::solve_mixed( queue, pd_sdotplan, inputs.power_diagram, inputs.dom_cell, inputs.dom_cell_d, " if mixed else
                       "sdotplan::solve<TK_sdotplan>( queue, pd_sdotplan, inputs.power_diagram, inputs.dom_cell, " )
        groups_produced = None
        if pd.group_rep.is_defined:                      # the virtual weights of the tree are written by the solver too
            groups_produced = ( RealTensor[ pd.num_point ](), RealTensor[ pd.num_agg ]() )
            pd_expr = f"{ pd_expr }.with_groups( outputs.group_vweights_out, outputs.group_agg_vweights_out )"
            pd_kwargs = dict( pd_kwargs, group_vweights_out = loom.out( groups_produced[ 0 ] ), group_agg_vweights_out = loom.out( groups_produced[ 1 ] ) )

        loom.ffi_call(
            "sdotplan_solve",
            # `handler` and not the default scaffolded kernel: this body IS the handler. It is
            # HOST code -- it needs the `queue`, and it drives its own parallelism ( a hundred
            # diagrams in a single call ), so there is no per-item functor nor `run_parallel`
            # to generate around it. See the docstring of `FfiCode`.
            # `inline`: the body IS that of the handler, loom only writes its wrapper
            # ( `void kernel( queue, batch_axes, args )` ). It is HOST code -- it needs the
            # `queue`, and it drives its own parallelism ( a hundred diagrams in a single call ),
            # so there is no per-item functor nor `run_parallel` to generate around it.
            FfiCode.inline( includes = [ "sdot/sdotplan/Solve.h" ],
                sources = [ "sdot/sdotplan/Linear.cpp" ], externals = [ "eigen" ],
                code = "\n".join( [
                    # the expressions that `PowerDiagram` generates name `inputs` / `outputs` ( the shape
                    # of a per-item kernel ): we FIND them again here under their name, and nothing needs to know it
                    "auto &inputs = args.inputs; auto &outputs = args.outputs;",
                    "using TK_sdotplan = std::conditional_t<CT_VALUE( inputs.options.kernel_fp_size ) == 64, double, float>;",
                    f"auto pd_sdotplan = { pd_expr };",
                    "sdotplan::SolverOptions os;",
                    "sdotplan::NewtonOptions &no = os.newton;",
                    "no.tol_abs = double( inputs.options.mass_tol ); no.tol_rel = double( inputs.options.mass_rtol ); no.t_min = double( inputs.options.t_min );",
                    "no.mult_ok = double( inputs.options.mult_ok ); no.factor = double( inputs.options.factor ); no.beta0 = double( inputs.options.beta0 );",
                    "no.mult_lim = double( inputs.options.mult_lim ); no.confidence = double( inputs.options.confidence );",
                    "no.maxit = int( SI( inputs.options.max_iter ) ); no.max_backtracks = int( SI( inputs.options.max_backtracks ) );",
                    "no.step = int( SI( inputs.options.step ) ); no.trace = SI( inputs.options.trace ) != 0;",
                    "no.residual = int( SI( inputs.options.residual ) ); no.power = double( inputs.options.residual_power ); no.switch_residual = double( inputs.options.residual_switch );",
                    "os.lin = sdotplan::Lin( int( SI( inputs.options.lin ) ) ); os.cap0 = SI( inputs.options.cap0 );",
                    "os.lin_options.tol = double( inputs.options.lin_tol ); os.lin_options.mg_agg = int( SI( inputs.options.mg_agg ) );",
                    "os.lin_options.mg_recycle = int( SI( inputs.options.mg_recycle ) ); os.lin_options.mg_rebuild = int( SI( inputs.options.mg_rebuild ) ); os.lin_options.mg_stop = int( SI( inputs.options.mg_stop ) ); os.lin_options.mg_nu = int( SI( inputs.options.mg_nu ) );",
                    "os.continuation = int( SI( inputs.options.continuation ) ); os.continuation_threshold = double( inputs.options.conv_threshold );",
                    "os.conv_s0 = double( inputs.options.conv_s0 ); os.conv_ratio = double( inputs.options.conv_ratio ); os.conv_min = double( inputs.options.conv_min );",
                    "os.agg_margin = double( inputs.options.agg_margin ); os.agg_gap = double( inputs.options.agg_gap ); os.agg_nb_dups = SI( inputs.options.agg_nb_dups ); os.keep_start = SI( inputs.options.keep_start ) != 0;",
                    "os.surprise = double( inputs.options.surprise ); os.spread.on = SI( inputs.options.spread_matrix ) != 0; os.spread.way = int( SI( inputs.options.spread_matrix ) ) - 1;",
                    f"{ solve_call }{ dist_expr }, inputs.nu, inputs.w0, inputs.dups, inputs.start_box, os, "
                    "outputs.weights, outputs.history, outputs.stats, outputs.cell_masses, outputs.barycenters, outputs.cost, outputs.clusters );",
                ] ) ),
            power_diagram = pd,
            dom_cell = dom,
            **mixed_kwargs,
            nu = self._masses,
            w0 = w0,
            dups = self._agg_dups,
            start_box = self._start_box( dst_dist, d ),
            options = options,
            weights = loom.out( weights ),
            # `nb_steps` is WRITTEN by the kernel ( the number of accepted steps ), so it must be
            # named: a `ShapeVar` that is not declared stays unbound, and the C++ only sees a null
            # view. The weights of each step, for their part, are only written if they were requested --
            # an unnamed `weights` stays observed, hence neither allocated nor read.
            history = loom.out( history, writes = ( [ "rows", "nb_steps", "weights" ] if settings.keep_weights
                                                    else [ "rows", "nb_steps" ] ),
                                capacities = { "nb_steps": int( settings.max_iter ) + 1 } ),
            stats = loom.out( stats ),
            cell_masses = loom.out( cell_masses ),
            barycenters = loom.out( barycenters ),
            cost = loom.out( cost ),
            clusters = loom.out( clusters ),
            has_dynamic_capacity = False,
            **pd_kwargs,
            **dist_kwargs,
        )
        pd._solver_weights_after( pd_produced )
        if groups_produced is not None:
            pd.group_vweights, pd.group_agg_vweights = groups_produced[ 0 ].raw, groups_produced[ 1 ].raw

        #: the weights of the power diagram of the plan, `[ n ]` ( defined up to a constant: `weights[ 0 ] == 0` )
        self.weights = weights
        self._weights_fit = weights
        #: the mass of each cell, `[ n ]`
        self.cell_masses = cell_masses
        #: the barycenter of each cell, `[ n, d ]` ( its dirac if the cell is empty ) -- with a periodicity, next to the dirac
        #: as it was given ( the cells are built around the folded diracs: the folding is undone here )
        self.barycenters = barycenters if pd._periodic is None else RealTensor[ pd.num_point, pd.dim ]( pd.unfold( barycenters.raw ) )
        #: the transport cost, `W_2^2`
        self.cost = cost
        self._clusters = clusters
        self._read_stats( stats, settings )
        if getattr( self, "_grid_note", None ) is not None:
            self.stats.setdefault( "grid_fallback", self._grid_note )
        self._read_history( history, settings, pd )
        self._settle_duplicates( settings )
        self._check_converged( settings )

    @staticmethod
    def _start_box( dist, d ):
        """THE BOX THE STARTING POINT PACKS THE SEEDS IN, `[ flag, lo, hi ]` ( `sdotplan/Solve.h::similarity` ): what the target says lies
        inside its support ( `Distribution.inscribed_box` ), flag 1 -- or flag 0, and the solver takes the box of the domain."""
        box = dist.inscribed_box() if hasattr( dist, "inscribed_box" ) else None
        vals = np.zeros( 2 * d + 1 ) if box is None else np.concatenate( [ [ 1.0 ], np.asarray( box[ 0 ], dtype = float ), np.asarray( box[ 1 ], dtype = float ) ] )
        return RealTensor[ Axis( ShapeVar( 2 * d + 1 ), name = "num_start_box" ) ]( vals )

    def _build_grid( self, problem, settings, g, w0_given ):
        """THE DEDICATED SOLVER OF THE DIRACS OF A GRID ( `grid/GridNewton2D.h` ): N x Nb seeds, the target on the box of the grid.
        The uniform density in SIMD, any other through sdot's cells. Coarse to fine unless `weights0` ( or a plan ) is given. One
        call; the outputs are those of `sdotplan/Solve.h` ( no history: one row, the end )."""
        src_dist, dst_dist = problem.source, problem.target
        tun = settings.tuning
        N, Nb, h, origin = g[ "N" ], g[ "Nb" ], g[ "h" ], g[ "origin" ]
        def axis( m, name ):
            return Axis( ShapeVar( int( m ) ), name = name )
        # the diagram of the plan ( no positions ): what `power_diagram()`, the domain and the distribution's call read
        with loom.concrete_eval():
            self._pd = PowerDiagram( None, None, accelerator = src_dist.grid, kernel_dtype = settings.kernel_dtype, distribution = dst_dist )
        pd = self._pd
        self._masses = RealTensor[ pd.num_point ]( src_dist.weights.raw )
        self._dup_note = "checked ( a grid: no duplicates )"
        self._agg_dups, self._agg_margin, self._agg_gap, self._agg_nb_dups, self._exact_dups = None, 0.0, 0.0, 0, None

        weights = RealTensor[ pd.num_point ]()
        cell_masses = RealTensor[ pd.num_point ]()
        barycenters = RealTensor[ pd.num_point, pd.dim ]()
        cost = RealTensor()
        stats = RealTensor[ axis( len( _STATS ), "num_stat" ) ]()
        from loom.tensor.host import to_host
        w0 = None if w0_given is None else RealTensor[ pd.num_point ]( np.asarray( to_host( getattr( w0_given, "raw", w0_given ) ), dtype = np.float64 ).reshape( -1 ) )
        opts = [ N, origin[ 0 ], origin[ 1 ], h, float( settings.tol ), float( tun.mass_rtol ), tun.grid_ctol, tun.grid_n0, int( settings.max_iter ),
                 tun.grid_cg_rtol, 0.0 if w0 is None else 1.0,
                 0.0 if settings.continuation == "never" else float( tun.conv_threshold ), Nb, *_grid_robust_options( tun, self._grid_step ) ]
        pot = _potential_pixels( dst_dist, settings )
        opts += pot
        nv = pot[ 4 ] * pot[ 5 ] * 4
        potential = RealTensor[ axis( max( nv, 1 ), "num_potential" ) ]()
        # ( `dp`: the parameters of the density, physical; `Sh2 = n^2 h_n^2`, the factor of the densities in index units )
        kind, dist_kwargs, dom_kwargs = g[ "kind" ], {}, {}
        prm = g[ "prm" ] if g[ "prm" ] is not None else np.zeros( 1 )
        if kind == "unit":
            integ = "[&]( int, int, double, double, double ) { return sdot::grid::UnitCells{}; }"
        elif kind == "image":
            integ = ( "[&]( int, int, double hl, double blur, double area ) { const int nx = int( dp[ 0 ] ), ny = int( dp[ 1 ] ); "
                      "return sdot::grid::ImageCells( nx, ny, dp.data() + 2, dp.data() + 3 + nx, dp.data() + 4 + nx + ny, ox, oy, hl, area, blur ); }" )
        elif kind == "gauss":
            integ = "[&]( int, int, double hl, double blur, double area ) { return sdot::grid::GaussCells( int( dp[ 0 ] ), dp.data() + 1, ox, oy, hl, area, blur ); }"
        else:
            dist_expr, _, dist_kwargs = pd._dist_for()
            dom_kwargs = dict( dom_cell = pd._domain_cell() )
            integ = ( "[&]( int na, int nb, double hl, double blur, double area ) { return sdot::grid::DistCells<DECAYED_TYPE_OF( inputs.dom_cell ),DECAYED_TYPE_OF( "
                      f"{ dist_expr } ),TK_grid>( inputs.dom_cell, { dist_expr }, na, nb, ox, oy, hl, area, blur ); }}" )
        loom.ffi_call(
            "sdot_grid_solve_2d",
            FfiCode.inline( includes = [ "sdot/grid/GridNewton2D.h" ], sources = [ "sdot/sdotplan/Linear.cpp" ], externals = [ "eigen" ], code = "\n".join( [
                "auto &inputs = args.inputs; auto &outputs = args.outputs;",
                "using TK_grid = double;",
                "auto op = [&]( int k ) { return double( inputs.options( k ) ); };",
                "const int N = int( op( 0 ) ), Nb = int( op( 12 ) ); const double ox = op( 1 ), oy = op( 2 ), h = op( 3 );",
                "sdot::grid::Options o; o.tol_abs = op( 4 ); o.tol_rel = op( 5 ); o.ctol = op( 6 ); o.n0 = int( op( 7 ) ); o.max_iter = int( op( 8 ) ); o.cg_rtol = op( 9 ); o.conv_threshold = op( 11 ); "
                "o.residual = int( op( 13 ) ); o.robust = int( op( 14 ) ); o.step = int( op( 15 ) );",
                "const SI n = SI( N ) * Nb;",
                "std::vector<double> dp( inputs.dens_prm.shape( 0 ) ); for ( size_t q = 0; q < dp.size(); ++q ) dp[ q ] = double( inputs.dens_prm( SI( q ) ) );",
                "std::vector<double> nu( n ), w0v, w( n ), m( n ), b( 2 * n );",
                "for ( SI i = 0; i < n; ++i ) nu[ i ] = double( inputs.nu( i ) );",
                "double s = 0; for ( double v : nu ) s += v; for ( double &v : nu ) v /= s;",
                "if ( op( 10 ) != 0 ) { w0v.resize( n ); for ( SI i = 0; i < n; ++i ) w0v[ i ] = double( inputs.w0( i ) ); }",
                "std::vector<double> pv; if ( op( 20 ) != 0 ) { o.pot = { int( op( 20 ) ), int( op( 21 ) ), op( 16 ), op( 17 ), op( 18 ), op( 19 ), nullptr }; "
                "pv.resize( size_t( o.pot.nx ) * o.pot.ny * 4 ); o.pot.out = pv.data(); }",
                "double c = 0;",
                f"auto st = sdot::grid::solve( queue, N, Nb, ox, oy, h, { integ }, nu.data(), w0v.empty() ? nullptr : w0v.data(), o, w.data(), m.data(), b.data(), c );",
                "for ( SI i = 0; i < n; ++i ) { outputs.weights( i ) = w[ i ]; outputs.cell_masses( i ) = m[ i ]; "
                "outputs.barycenters( i, 0 ) = b[ 2 * i ]; outputs.barycenters( i, 1 ) = b[ 2 * i + 1 ]; }",
                "outputs.cost = c;",
                "for ( SI k = 0; k < SI( outputs.potential.shape( 0 ) ); ++k ) outputs.potential( k ) = k < SI( pv.size() ) ? pv[ k ] : 0.0;",
                "for ( SI k = 0; k < SI( outputs.stats.shape( 0 ) ); ++k ) outputs.stats( k ) = 0;",
                "auto put = [&]( int k, double v ) { outputs.stats( k ) = v; };",
                f"put( { _STATS.index( 'status' ) }, st.status ); put( { _STATS.index( 'residual' ) }, st.residual ); "
                f"put( { _STATS.index( 'residual0' ) }, st.residual0 ); put( { _STATS.index( 'nb_iter' ) }, st.nb_iter ); "
                f"put( { _STATS.index( 'nb_diag' ) }, st.nb_diag ); put( { _STATS.index( 'nb_backtracks' ) }, st.nb_backtracks ); "
                f"put( { _STATS.index( 't_diag' ) }, st.t_diag ); put( { _STATS.index( 't_lin' ) }, st.t_lin ); "
                f"put( { _STATS.index( 'domain_mass' ) }, st.domain_mass ); put( { _STATS.index( 'lin_nb_iter' ) }, st.lin_nb_iter ); "
                f"put( { _STATS.index( 't_total' ) }, st.t_total ); put( { _STATS.index( 'nb_continuation_steps' ) }, st.nb_levels ); "
                f"put( { _STATS.index( 'residual_full' ) }, st.residual );",
            ] ) ),
            nu = self._masses,
            options = RealTensor[ axis( len( opts ), "num_grid_opt" ) ]( np.asarray( opts, dtype = np.float64 ) ),
            dens_prm = RealTensor[ axis( len( prm ), "num_dens_prm" ) ]( np.asarray( prm, dtype = np.float64 ) ),
            weights = loom.out( weights ), cell_masses = loom.out( cell_masses ), barycenters = loom.out( barycenters ),
            cost = loom.out( cost ), stats = loom.out( stats ), potential = loom.out( potential ),
            has_dynamic_capacity = False,
            w0 = w0 if w0 is not None else RealTensor[ pd.num_point ]( np.zeros( N * Nb ) ), **dom_kwargs, **dist_kwargs,
        )
        # ( `pd` gets its weights in `power_diagram()`, when asked: setting them redoes the majorants of its tree )
        self.weights = weights
        self._weights_fit = weights
        self.cell_masses = cell_masses
        self.barycenters = barycenters
        self.cost = cost
        self._clusters = None
        self._potentials = potential.value.reshape( pot[ 4 ], pot[ 5 ], 4 ) if nv else None
        self._read_stats( stats, settings )
        self.stats[ "grid_solver" ] = { "unit": "dedicated ( uniform density )", "image": "dedicated ( image )", "gauss": "dedicated ( gaussians )" }.get( kind, "dedicated ( sdot cells )" )
        self.history = []
        self._groups, self._group_pd = None, None

    def _after_grid( self, problem, settings, verbose, warm ):
        """THE END OF A DEDICATED 2D GRID SOLVE ( `_build_grid`, `_build_grid_card` ): what it could not solve -- a failure, or out of
        iterations ( the solver has already tried its width continuation, `grid/GridSteps.h` ) -- goes to the GENERIC solver on the
        grid's positions ( its own continuation, `sdotplan/Solve.h` ); `stats[ "grid_fallback" ]` then says what the dedicated one
        ended with"""
        st = self.stats
        if ( _GRID_ROBUST_ALL & 32 ) and not loom.is_traced( st[ "residual" ] ) and st[ "status" ] in ( "failure", "max iterations" ) \
                and settings.continuation != "never" and settings.tuning.grid_fallback:
            note = f"{ st[ 'grid_solver' ] }: { st[ 'status' ] }, residual { float( st[ 'residual' ] ):.3e} after { int( st[ 'nb_iter' ] ) } steps"
            if verbose:
                print( f"  the dedicated grid solver did not converge ( { note } ): the generic solver on the positions" )
            generic = copy.copy( settings )
            generic.tuning = copy.copy( settings.tuning )
            generic.tuning.grid_solver = "cells"
            self._build( _on_positions( problem ), generic, verbose, warm )
            self.stats[ "grid_fallback" ] = note
            return
        self._check_converged( settings )

    def _build_grid3( self, problem, settings, g, w0_given ):
        """THE DEDICATED SOLVER OF THE DIRACS OF A 3D GRID ( `grid/GridNewton3D.h`, a skeleton ): the uniform density on the box of the grid,
        the cells by their octant pieces. As `_build_grid`."""
        src_dist, dst_dist = problem.source, problem.target
        tun = settings.tuning
        N, h, origin = g[ "N" ], g[ "h" ], g[ "origin" ]
        def axis( m, name ):
            return Axis( ShapeVar( int( m ) ), name = name )
        # ( the domain is the box of the grid, said: without it the cells of the border are cut by the support of the density only, and
        # their faces are not -- the masses and their derivatives would disagree there )
        from .PowerDiagram import box_half_spaces
        with loom.concrete_eval():
            self._pd = PowerDiagram( None, None, accelerator = src_dist.grid, kernel_dtype = settings.kernel_dtype, distribution = dst_dist,
                                     boundaries = box_half_spaces( origin, origin + np.array( N ) * h ) )
        pd = self._pd
        self._masses = RealTensor[ pd.num_point ]( src_dist.weights.raw )
        self._dup_note = "checked ( a grid: no duplicates )"
        self._agg_dups, self._agg_margin, self._agg_gap, self._agg_nb_dups, self._exact_dups = None, 0.0, 0.0, 0, None
        weights = RealTensor[ pd.num_point ]()
        cell_masses = RealTensor[ pd.num_point ]()
        barycenters = RealTensor[ pd.num_point, pd.dim ]()
        cost = RealTensor()
        stats = RealTensor[ axis( len( _STATS ), "num_stat" ) ]()
        from loom.tensor.host import to_host
        n = int( np.prod( N ) )
        w0 = None if w0_given is None else RealTensor[ pd.num_point ]( np.asarray( to_host( getattr( w0_given, "raw", w0_given ) ), dtype = np.float64 ).reshape( -1 ) )
        opts = [ *N, *origin, h, float( settings.tol ), float( tun.mass_rtol ), tun.grid_ctol, tun.grid_n0, int( settings.max_iter ),
                 tun.grid_cg_rtol, 0.0 if w0 is None else 1.0, float( _STEP[ self._grid_step ] ) ]
        dist_kwargs, dom_kwargs = {}, {}
        if g[ "kind" ] == "unit":
            integ = "[]( const int *, double, double ) { return sdot::grid::Unit3{}; }"
        else:
            dist_expr, _, dist_kwargs = pd._dist_for()
            dom_kwargs = dict( dom_cell = pd._domain_cell() )
            integ = ( "[&]( const int *nl, double hl, double volume ) { return sdot::grid::DistCells3<DECAYED_TYPE_OF( inputs.dom_cell ),DECAYED_TYPE_OF( "
                      f"{ dist_expr } ),TK_grid>( inputs.dom_cell, { dist_expr }, nl, o3, hl, volume ); }}" )
        loom.ffi_call(
            "sdot_grid_solve_3d",
            FfiCode.inline( includes = [ "sdot/grid/GridNewton3D.h" ], sources = [ "sdot/sdotplan/Linear.cpp" ], externals = [ "eigen" ], code = "\n".join( [
                "auto &inputs = args.inputs; auto &outputs = args.outputs;",
                "using TK_grid = double;",
                "auto op = [&]( int k ) { return double( inputs.options( k ) ); };",
                "const int N[ 3 ] = { int( op( 0 ) ), int( op( 1 ) ), int( op( 2 ) ) }; const double o3[ 3 ] = { op( 3 ), op( 4 ), op( 5 ) }, h = op( 6 );",
                "sdot::grid::Options o; o.tol_abs = op( 7 ); o.tol_rel = op( 8 ); o.ctol = op( 9 ); o.n0 = int( op( 10 ) ); o.max_iter = int( op( 11 ) ); o.cg_rtol = op( 12 ); o.step = int( op( 14 ) );",
                "const SI n = SI( N[ 0 ] ) * N[ 1 ] * N[ 2 ];",
                "std::vector<double> nu( n ), w0v, w( n ), m( n ), b( 3 * n );",
                "for ( SI i = 0; i < n; ++i ) nu[ i ] = double( inputs.nu( i ) );",
                "double s = 0; for ( double v : nu ) s += v; for ( double &v : nu ) v /= s;",
                "if ( op( 13 ) != 0 ) { w0v.resize( n ); for ( SI i = 0; i < n; ++i ) w0v[ i ] = double( inputs.w0( i ) ); }",
                "double c = 0;",
                f"auto st = sdot::grid::solve3( queue, N, o3, h, { integ }, nu.data(), w0v.empty() ? nullptr : w0v.data(), o, w.data(), m.data(), b.data(), c );",
                "for ( SI i = 0; i < n; ++i ) { outputs.weights( i ) = w[ i ]; outputs.cell_masses( i ) = m[ i ]; "
                "for ( int d = 0; d < 3; ++d ) outputs.barycenters( i, d ) = b[ 3 * i + d ]; }",
                "outputs.cost = c;",
                "for ( SI k = 0; k < SI( outputs.stats.shape( 0 ) ); ++k ) outputs.stats( k ) = 0;",
                "auto put = [&]( int k, double v ) { outputs.stats( k ) = v; };",
                f"put( { _STATS.index( 'status' ) }, st.status ); put( { _STATS.index( 'residual' ) }, st.residual ); "
                f"put( { _STATS.index( 'residual0' ) }, st.residual0 ); put( { _STATS.index( 'nb_iter' ) }, st.nb_iter ); "
                f"put( { _STATS.index( 'nb_diag' ) }, st.nb_diag ); put( { _STATS.index( 'nb_backtracks' ) }, st.nb_backtracks ); "
                f"put( { _STATS.index( 't_diag' ) }, st.t_diag ); put( { _STATS.index( 't_lin' ) }, st.t_lin ); "
                f"put( { _STATS.index( 'domain_mass' ) }, st.domain_mass ); put( { _STATS.index( 'lin_nb_iter' ) }, st.lin_nb_iter ); "
                f"put( { _STATS.index( 't_total' ) }, st.t_total ); put( { _STATS.index( 'nb_continuation_steps' ) }, st.nb_levels ); "
                f"put( { _STATS.index( 'residual_full' ) }, st.residual );",
            ] ) ),
            nu = self._masses,
            options = RealTensor[ axis( len( opts ), "num_grid_opt" ) ]( np.asarray( opts, dtype = np.float64 ) ),
            weights = loom.out( weights ), cell_masses = loom.out( cell_masses ), barycenters = loom.out( barycenters ),
            cost = loom.out( cost ), stats = loom.out( stats ),
            has_dynamic_capacity = False,
            w0 = w0 if w0 is not None else RealTensor[ pd.num_point ]( np.zeros( n ) ), **dom_kwargs, **dist_kwargs,
        )
        self.weights = weights
        self._weights_fit = weights
        self.cell_masses = cell_masses
        self.barycenters = barycenters
        self.cost = cost
        self._clusters = None
        self._read_stats( stats, settings )
        self.stats[ "grid_solver" ] = "dedicated 3D ( uniform density )" if g[ "kind" ] == "unit" else "dedicated 3D ( sdot cells )"
        self.history = []
        self._groups, self._group_pd = None, None
        self._check_converged( settings )

    def _build_grid_card( self, problem, settings, g, w0_given, verbose = False ):
        """THE CARD'S SOLVER OF THE DIRACS OF A GRID ( `gpu/GridNewton2D.cuh` ): `_build_grid` on a CUDA device, the same steps, options
        and outputs, in one call. The density: uniform, an `Image` on a regular grid, isotropic gaussians ( `_card_grid` )."""
        src_dist, dst_dist = problem.source, problem.target
        tun = settings.tuning
        N, Nb, h, origin = g[ "N" ], g[ "Nb" ], g[ "h" ], g[ "origin" ]
        def axis( m, name ):
            return Axis( ShapeVar( int( m ) ), name = name )
        with loom.concrete_eval():
            self._pd = PowerDiagram( None, None, accelerator = src_dist.grid, kernel_dtype = settings.kernel_dtype, distribution = dst_dist )
        pd = self._pd
        self._masses = RealTensor[ pd.num_point ]( src_dist.weights.raw )
        self._dup_note = "checked ( a grid: no duplicates )"
        self._agg_dups, self._agg_margin, self._agg_gap, self._agg_nb_dups, self._exact_dups = None, 0.0, 0.0, 0, None

        weights = RealTensor[ pd.num_point ]()
        cell_masses = RealTensor[ pd.num_point ]()
        barycenters = RealTensor[ pd.num_point, pd.dim ]()
        cost = RealTensor()
        stats = RealTensor[ axis( len( _STATS ), "num_stat" ) ]()
        w0 = None if w0_given is None else RealTensor[ pd.num_point ]( getattr( w0_given, "raw", w0_given ) )
        kind = g[ "kind" ]
        # ( the order of `gpu/GridNewton2D.cuh::solve_call` )
        opts = [ N, origin[ 0 ], origin[ 1 ], h, float( settings.tol ), float( tun.mass_rtol ), tun.grid_ctol, tun.grid_n0, int( settings.max_iter ),
                 tun.grid_cg_rtol, 0.0 if w0 is None else 1.0, { "unit": 0, "image": 1, "gauss": 2, "image1": 3 }[ kind ], *g.get( "geom", [ 0.0 ] * 6 ),
                 float( bool( verbose ) ), Nb, 1.0, 0.0 if settings.continuation == "never" else float( tun.conv_threshold ), *_grid_robust_options( tun, self._grid_step ) ]
        pot = _potential_pixels( dst_dist, settings )
        opts += pot
        nv = pot[ 4 ] * pot[ 5 ] * 4
        potential = RealTensor[ axis( max( nv, 1 ), "num_potential" ) ]()
        prm = g[ "prm" ] if g[ "prm" ] is not None else np.zeros( 1 )
        loom.ffi_call(
            "sdot_grid_solve_2d_card",
            FfiCode.inline( "sdot::gpu2d::grid::solve_call( queue, args.allocator, args.inputs.nu, args.inputs.w0, args.inputs.options, args.inputs.dens_prm, "
                            "args.outputs.weights, args.outputs.cell_masses, args.outputs.barycenters, args.outputs.cost, args.outputs.stats, args.outputs.potential );",
                            includes = [ "sdot/gpu/GridNewton2D.cuh" ], allocator = True ),
            nu = self._masses,
            options = RealTensor[ axis( len( opts ), "num_grid_opt" ) ]( np.asarray( opts, dtype = np.float64 ) ),
            dens_prm = RealTensor[ axis( len( prm ), "num_dens_prm" ) ]( np.asarray( prm, dtype = np.float64 ) ),
            w0 = w0 if w0 is not None else RealTensor[ pd.num_point ]( np.zeros( N * Nb ) ),
            weights = loom.out( weights ), cell_masses = loom.out( cell_masses ), barycenters = loom.out( barycenters ),
            cost = loom.out( cost ), stats = loom.out( stats ), potential = loom.out( potential ),
            has_dynamic_capacity = False,
        )
        self.weights = weights
        self._weights_fit = weights
        self.cell_masses = cell_masses
        self.barycenters = barycenters
        self.cost = cost
        self._clusters = None
        self._potentials = potential.value.reshape( pot[ 4 ], pot[ 5 ], 4 ) if nv else None
        self._read_stats( stats, settings )
        self.stats[ "grid_solver" ] = { "unit": "dedicated card ( uniform density )", "image": "dedicated card ( image )", "gauss": "dedicated card ( gaussians )",
                                        "image1": "dedicated card ( image of degree 1 )" }[ kind ]
        self.history = []
        self._groups, self._group_pd = None, None

    def _aggregation_inputs( self, pos_raw, settings, n ):
        """THE AGGREGATION'S INPUTS ( `sdotplan/Aggregation.h` ): `_agg_margin` ( 0: off ), and the EXACT DUPLICATES, which the
        diagram cannot see ( no plane between two equal points ): `_agg_dups` ( `2 k` values, the pairs `( dup, rep )`, one
        dummy pair when there is none ), `_agg_nb_dups`, `_agg_gap`. Found by a hash of the positions when they are readable on the host;
        traced positions ( `jax.jit` ) are not checked ( `stats[ "duplicates" ]` says so ). The near-coincident pairs are
        found by the solver itself, on its diagrams."""
        import numpy as np
        self._agg_margin, self._agg_gap, self._agg_nb_dups = 0.0, 0.0, 0
        self._dup_note = "not checked ( aggregate = False )"
        self._exact_dups = None
        dup = rep = np.zeros( 0, dtype = np.int64 )
        if getattr( self, "_solver_groups", None ) is not None:
            # GROUPS: the diagram splits what the doubles cannot separate, Newton runs on all its weights -- nothing to merge; the
            # margin is that of the criterion with which the solver finds the pairs that need to join the groups
            self._dup_note = "checked ( groups )"
            margin = getattr( settings.tuning, "aggregation_margin", None )
            self._agg_margin = float( _AGGREGATE_MARGIN if margin is None else margin )
        elif settings.aggregate:
            margin = getattr( settings.tuning, "aggregation_margin", None )
            self._agg_margin = float( _AGGREGATE_MARGIN if margin is None else margin )
            if pos_raw is None:
                self._dup_note = "checked ( a grid: no duplicates )"
            elif loom.is_traced( pos_raw ):
                self._dup_note = "not checked ( traced positions )"
            else:
                from loom.tensor.host import to_host     # any framework, any device ( a cupy array refuses `np.asarray` )
                P = np.asarray( to_host( pos_raw ), dtype = np.float64 ).reshape( n, -1 )
                dup, rep = getattr( self, "_dup_hash", None ) or exact_duplicates( P )        # ( the hash of `_groups_for`, if any )
                self._dup_note = "checked"
                self._exact_dups = ( dup, rep ) if len( dup ) else None
                if len( dup ):
                    ext = P.max( axis = 0 ) - P.min( axis = 0 )
                    scale2 = max( float( ( P * P ).sum( axis = 1 ).max() ), float( ( ext * ext ).sum() ) )
                    self._agg_gap = _DUPLICATE_GAP * ( scale2 if scale2 > 0 else 1.0 )
                    self._agg_nb_dups = len( dup )
        k = max( len( dup ), 1 )
        rows = np.zeros( ( k, 2 ), dtype = np.int64 )
        rows[ :len( dup ), 0 ] = dup
        rows[ :len( dup ), 1 ] = rep
        self._agg_dups = IntTensor[ Axis( ShapeVar( 2 * k ), name = "num_dup" ), dict( size = 64 ) ]( rows.reshape( -1 ) )

    @staticmethod
    def _card_memory_kw( n, settings, dim = 2 ):
        """what `CardMemory.card_solve_bytes` needs to know of the card's solve of `n` seeds with these `settings` ( the same
        choices as `_build_card`: the kernels, the linear solver and its levels, the last pass's slots )"""
        from .AaBsp import AaBsp
        from .PowerDiagram_Bsp import PowerDiagram_Bsp, card_overflow_slot_bytes, card_overflow_warps_for, card_variant_for
        tun = settings.tuning
        nodes = AaBsp.max_nb_nodes_for( n )
        widest = card_variant_for( 32 if settings.precision == "fp32" else 64, n, nodes, dim )
        warps = card_overflow_warps_for( widest, n, PowerDiagram_Bsp.card_max_vertices, PowerDiagram_Bsp.card_overflow_warps,
                                         PowerDiagram_Bsp.card_overflow_bytes )
        warps = ( warps + 3 ) // 4 * 4                    # ( whole blocks of four warps, `Overflow::sized`, `Slots::sized` )
        overflow_bytes = warps * card_overflow_slot_bytes( widest, n, PowerDiagram_Bsp.card_max_vertices )
        lin_name = tun.linear_solver
        linear = "host" if getattr( tun, "linear_host", False ) or lin_name == "cholesky" else "cg" if lin_name == "cg" else "mg"
        return dict( nb_nodes = nodes, precision = settings.precision, linear = linear,
                     mg_float = ( getattr( tun, "mg_precision", None ) or _CARD_MG_PRECISION ) == "float",
                     recycle = 2 if tun.mg_recycle is None else int( tun.mg_recycle ),
                     shift = int( tun.mg_pack or _CARD_MG_PACK[ dim ] ).bit_length() - 1,
                     smoothed = 1 if getattr( tun, "mg_smoothed", None ) is None else int( tun.mg_smoothed ),
                     stop = min( max( int( tun.mg_stop or 64 ), 16 ), 2048 ),
                     overflow_bytes = overflow_bytes, max_iter = int( settings.max_iter ),
                     keep_weights = bool( settings.keep_weights ), dim = dim,
                     classical = bool( getattr( tun, "mg_classical", None ) ) and not ( isinstance( tun.mg_classical, ( int, float ) ) and tun.mg_classical < 0 ),
                     watch = not ( getattr( tun, "mg_watch", None ) is False or ( isinstance( getattr( tun, "mg_watch", None ), ( int, float ) )
                                                                                 and tun.mg_watch < 0 ) ) )

    def _card_image3_blur( self, dens, settings, pd ):
        """whether the card's solve of a 3D image of degree 0 may continue ( `DensityHost3D.cuh`: two blurred images of doubles ):
        not with `continuation = "never"`, nor when the card has no room for them -- `"always"` then refuses, toward the CPU"""
        if settings.continuation == "never":
            return False
        from .CardMemory import card_pool, card_solve_bytes
        extra = 2 * 8 * int( np.prod( dens[ "shape" ] ) )
        pool = card_pool()
        if pool is None:
            return True
        n = int( pd.nb_points.value )
        need = extra + sum( card_solve_bytes( n, **self._card_memory_kw( n, settings, 3 ) ).values() )
        if pool[ 0 ] - pool[ 1 ] >= need:
            return True
        if settings.continuation == "always":
            raise NotImplementedError( f"SdotPlanNd on a CUDA device: the width continuation of this image blurs it twice on the card "
                                       f"( { extra / 2 ** 30 :.2f} GiB ), which the card has no room for besides the solve. Use the "
                                       "CPU device ( LOOM_DEVICE=cpu ), or `continuation = 'auto'` / `'never'`" )
        return False

    @staticmethod
    def _check_card_memory( n, settings, jitted = False, dim = 2 ):
        """THE CARD'S MEMORY, before the tree and the solve ( `CardMemory.check_card_memory` ): a `MemoryError` that says what
        to do when the solve of `n` seeds does not fit in what XLA's pool has left. A VARIANT is chosen here when it helps: the
        multigrid's recycled solutions ( 16 bytes per seed each ) are given up, one then the other, before refusing -- unless
        `mg_recycle` was set. Returns the recycled solutions to ask the card for ( `None`: the default ). `jitted`: while
        tracing, the program's own buffers are counted from the shapes ( `card_solve_bytes( jitted = True )` ), which the pool
        cannot show yet -- so that a jitted solve gives up its recycled solutions, or refuses, BEFORE XLA's ten seconds."""
        from .CardMemory import check_card_memory
        kw = { **SdotPlanNd._card_memory_kw( n, settings, dim ), "jitted": bool( jitted ) }
        if kw[ "linear" ] != "mg" or settings.tuning.mg_recycle is not None:
            check_card_memory( n, **kw )
            return None
        first = None
        for recycle in ( 2, 1, 0 ):
            try:
                check_card_memory( n, **{ **kw, "recycle": recycle } )
                return None if recycle == 2 else recycle
            except MemoryError as e:
                first = first or e
        raise first

    def _build_card( self, pd, settings, step, verbose, start_box ):
        """THE CARD'S SOLVE ( `src/sdot/include/sdot/gpu/Newton2D.cuh` ): the same Newton, the same options and outputs as the CPU's, in
        ONE ffi call whose handler drives the loop on the call's stream -- so it runs under `jax.jit` too. Taken in 2D and 3D,
        with the BSP tree and a box domain ( `PowerDiagram_Bsp._card_takes` ); anything else is refused here rather than solved
        on another path.

        IN 3D ( `gpu/Cell3D.cuh`'s cells, the same solver ): a constant density, a tetrahedral `Mesh`, gaussians, an `Image` of
        degree 0 to 3 ( `gpu/DensImage3D.cuh`: its pixels read in place, the width continuation of degree 0 blurred on the card when it
        has room for two copies, `_card_image3_blur` ) or a `CodimMesh` ( `gpu/DensCodim3D.cuh` ), the step `optimal` by default
        ( the search; `limits` is refused in `_build`, as on the CPU ), the multigrid's packets of 8 tree ranks ( `_CARD_MG_PACK` ),
        the rings for the sweeps after the first one ( `Tuning( card_rings )`, `gpu/Rings3D.cuh` ); a mixed solve that the float
        kernel finished takes its moments in float.

        The DENSITY in 2D ( `PowerDiagram_Bsp._card_solve_density`, `gpu/Density2D.cuh` ): a constant, an `Image` on a regular grid
        ( a diagonal frame, uniform knots; degree 0 to 3 ), a triangle `Mesh` ( degree 0 or 1 ), a `CodimMesh` of segments
        ( `gpu/DensCodim2D.cuh` ) or a sum of isotropic gaussians -- integrated on the cells' edges ( Green on the
        rows of the image, the polar corners and `erf`s of the gaussians ), never by cutting the cells. The WIDTH CONTINUATION
        is the CPU's ( `sdotplan/Continuation.h`: the same options, stages and targets; the image blurred on the card by the
        same filter, the gaussians widened ).

        What differs from the CPU ( said in `Newton2D.cuh` ): `step = "limits"` is the exact step of the area polynomials
        ( all the cells, from the accepted diagram's edges ) checked by the trial diagram, not the CPU's local limits with a
        first trial `beta` -- for a density that is not a constant, the frozen cells' masses bisected ( the CPU bisects exact
        cells ); the linear solver is the card's multigrid ( `"auto"`, `"mg"` ) or CG ( `"cg"` ), or the CPU's through a copy
        of the laplacian ( `"cholesky"`, or `Tuning( linear_host = True )` ); the moments of a gaussian density are
        closed forms ( the CPU's a quadrature )."""
        import numpy as np
        tun = settings.tuning
        reason = None
        dens = None
        d = pd.dim_count
        if d not in ( 2, 3 ):
            reason = f"the card solves in 2D and 3D ( not { d }D )"
        elif pd._periodic is not None and pd._periodic.linear is not None:
            reason = "with a periodicity, the card solves for groups of translations ( its cells walk the images; rotations and symmetries: the CPU )"
        elif not pd._card_takes( solver = True ):
            reason = "the card's cells take a box domain, the BSP tree and no neighbour memory"
        else:
            dens = pd._card_solve_density()
            if getattr( self, "_radial", None ) is not None and dens is not None and ( d != 2 or dens[ "kind" ] != "const" ):
                dens = None
                reason = ( "with a radial integrand ( `radial_func` ), the card integrates a constant density in 2D ( the gaussian of "
                           "each seed, `gpu/Cell2D.cuh::finish_radial` ) -- not an image, gaussians nor a mesh" )
            if self._sink is not None and dens is not None and ( d != 2 or dens[ "kind" ] not in ( "const", "mesh" ) ):
                dens = None
                reason = ( "with a sink ( partial transport ), the card integrates in the balls a constant density or a triangle "
                           "`Mesh`, in 2D only -- in 3D, or with an image or gaussians, the CPU solves it" )
            if pd._periodic is not None and dens is not None and dens[ "kind" ] != "const" and not pd._periodized and not dens.get( "periodized" ):
                dens = None                              # ( gaussians and meshes repeat themselves: `Distribution.periodized`; an image
                                                         # is repeated for the card by `PowerDiagram_Bsp._card_periodic_tiles` )
                reason = ( "with a periodicity, the card integrates a constant density ( a box, a polytope, an image of equal "
                           "values ), gaussians, a mesh, or an image whose box the group translates along its axes ( one period "
                           "per axis: the card repeats its pixels ) -- not this one" )
            if dens is None and reason is None and type( pd.distribution ).__name__ == "CodimMesh":
                reason = ( "the card integrates a `CodimMesh` ( segments in 2D, segments or triangles in 3D ) without a batch, its smoothed "
                           "pieces in closed form ( not `quadrature = True` )" )
            if dens is None and reason is None and pd._periodic is not None and type( pd.distribution ).__name__ == "Image":
                reason = ( "with a periodicity, the card repeats an image only when the group translates its box along its axes, "
                           "one period per axis ( a diagonal frame ) -- not this one" )
            if dens is None and reason is None:
                reason = ( "the card integrates a constant density, an `Image` on a regular grid ( a diagonal frame, uniform knots, "
                           "covering the box ), an `Image` of degree 1 to 3 covering the box, isotropic gaussians, a triangle `Mesh` or a `CodimMesh` of segments in 2D -- not this distribution" if d == 2 else
                           "in 3D the card integrates a constant density, an `Image` of degree 0 to 3 on a grid of diagonal frame "
                           "covering the box, isotropic gaussians, a tetrahedral `Mesh` or a `CodimMesh` -- not this distribution" )
        if reason is not None:
            raise NotImplementedError( f"SdotPlanNd on a CUDA device: { reason }. Use the CPU device ( LOOM_DEVICE=cpu ) "
                                       "for this problem." )
        if dens[ "kind" ] == "image3":
            dens = dict( dens, blur = self._card_image3_blur( dens, settings, pd ) )
        n = int( pd.nb_points.value )
        # THE KERNEL'S FLOAT, chosen here: `fp64` / `fp32` one kernel; `auto` / `mixed` the float kernel, then the double one
        # from the iteration where a float step stagnates ( `Newton2D.cuh`: a cut decided in float on a degenerate cloud stops
        # the merit from decreasing -- the lines with equal areas -- while elsewhere the float kernel's measures, re-solved in
        # double, reach the double's residual for a fifth of its time )
        from .PowerDiagram_Bsp import card_variant_for
        nodes = int( pd.tree.nb_bsp_nodes.value )
        nid = n * ( 1 if pd._periodic is None else len( pd._periodic.shifts ) )    # ( the cuts' identifiers: the images' too )
        if settings.precision in ( "auto", "mixed" ):
            variant = f"{ card_variant_for( 32, nid, nodes, d ) }, { card_variant_for( 64, nid, nodes, d ) }"
        else:
            variant = card_variant_for( 32 if settings.precision == "fp32" else 64, nid, nodes, d )
        # the cells' last pass: one budget for every diagram of the solve, sized on the widest kernel it runs
        overflow_warps = pd._card_overflow_warps( card_variant_for( 32 if settings.precision == "fp32" else 64, nid, nodes, d ) )

        # the linear solver: the card's ( `Linear2D.cuh` ), or a CPU one of `Linear.cpp` on a copy of the laplacian
        lin_name = tun.linear_solver
        if getattr( tun, "linear_host", False ) or lin_name == "cholesky":
            lin_kind = 2
        else:
            lin_kind = 0 if lin_name == "cg" else 1
        pack = int( tun.mg_pack or 0 )
        if pack and ( pack & ( pack - 1 ) ):
            raise ValueError( f"mg_pack must be a power of two ( got { pack } )" )
        if not pack and lin_kind != 2:                   # ( the card's multigrid: its packets per dimension; a host solver keeps its own )
            pack = _CARD_MG_PACK[ d ]
        opts = [ 0.0 ] * len( _CARD_OPTIONS )
        def put( name, v ):
            opts[ _CARD_OPTIONS.index( name ) ] = float( v )
        # the box where the similarity start packs the seeds ( `_start_box`: the target's inscribed box, flag 0 for the domain's )
        sb = np.asarray( start_box.raw, dtype = float ).reshape( -1 )
        put( "start_box", sb[ 0 ] )
        for k in range( d ):
            put( f"start_lo{ k }", sb[ 1 + k ] ); put( f"start_hi{ k }", sb[ 1 + d + k ] )
        put( "tol_abs", settings.tol ); put( "tol_rel", tun.mass_rtol ); put( "t_min", tun.t_min ); put( "mult_ok", tun.restart_factor )
        put( "factor", 0.9 ); put( "maxit", settings.max_iter ); put( "max_backtracks", tun.max_backtracks ); put( "step", _STEP[ step ] )
        put( "residual", _RESIDUAL[ tun.residual ] ); put( "power", tun.residual_power ); put( "switch", tun.residual_switch )
        put( "lin", lin_kind ); put( "host_method", _LIN[ lin_name ] ); put( "lin_tol", tun.linear_tol or 0.0 )
        put( "mg_agg", -1 if getattr( tun, "mg_agg", None ) is None else tun.mg_agg ); put( "mg_shift", pack.bit_length() - 1 if pack else 0 )
        recycle = tun.mg_recycle if tun.mg_recycle is not None else getattr( self, "_card_mg_recycle", None )
        put( "mg_recycle", -1 if recycle is None else recycle ); put( "mg_rebuild", tun.mg_rebuild or 0 )
        put( "mg_stop", tun.mg_stop or 0 ); put( "mg_nu", tun.mg_nu or ( _CARD_MG_NU[ d ] if lin_kind != 2 else 0 ) )
        put( "mg_kcycle", -1 if getattr( tun, "mg_kcycle", None ) is None else tun.mg_kcycle )
        put( "lin_maxit", 0 ); put( "trace", int( bool( verbose ) ) )
        mg_precision = getattr( tun, "mg_precision", None ) or _CARD_MG_PRECISION
        if mg_precision not in ( "float", "double" ):
            raise ValueError( f"mg_precision: 'float' or 'double' ( got { mg_precision !r } )" )
        put( "mg_float", int( mg_precision == "float" ) )
        put( "mg_smoothed", -1 if getattr( tun, "mg_smoothed", None ) is None else tun.mg_smoothed )
        # ( `gpu/Linear2D.cuh::LinOptions`: the classical coarsening, the centred cycle, the true residual's watch -- 0 their defaults )
        for k in ( "mg_classical", "mg_center", "mg_watch" ):
            v = getattr( tun, k, None )
            put( k, 0 if v is None else ( 1 if v is True else -1 if v is False else v ) )
        # inexact Newton ( `sdotplan/NewtonRules.h::ForcingRule` ): the default in 2D, unless a fixed `linear_tol` was asked for
        forcing = getattr( tun, "linear_forcing", None )
        if forcing is None and tun.linear_tol:
            forcing = False
        put( "lin_forcing", 0.0 if forcing is None else -1.0 if not forcing else 0.1 if forcing is True else float( forcing ) )
        # THE RINGS ( `gpu/Rings3D.cuh` ): 3D, a constant density, a box, no groups, no periodicity -- the sweeps after the first one
        # cut from the accepted diagram's graph; elsewhere the card walks. 0 the walk, 1 the rings ( stopped when they fall back too
        # often ), 2 the rings checked against the walk, 3 the rings never stopped
        rings = getattr( tun, "card_rings", True )
        if rings not in ( True, False, "check", "always" ):
            raise ValueError( f"card_rings: True, False, 'check' or 'always' ( got { rings !r } )" )
        put( "rings", { "check": 2, "always": 3 }.get( rings, int( rings ) if rings in ( True, False ) else 0 ) )
        put( "rings_r2auto", int( bool( getattr( tun, "card_rings_r2auto", False ) ) ) )
        # the CPU's surprise continuation, blurs only ( `Newton2D.cuh::run_surprised` ): OFF by default on the card -- without the CPU's
        # ramps it loses ( lmo 2026-12-06, bumps3 1e6 fp64, continuation auto: 43 it / 160 s against 39 it / 136 s without );
        # `Tuning( card_surprise = 0.5 )` turns it on
        put( "surprise", float( getattr( tun, "card_surprise", None ) or 0.0 ) )
        put( "continuation", _CONTINUATION[ settings.continuation ] ); put( "conv_threshold", tun.conv_threshold )
        put( "conv_s0", tun.conv_start or 0.0 ); put( "conv_ratio", tun.conv_ratio ); put( "conv_min", tun.conv_min or 0.0 )
        put( "conv_possible", int( dens.get( "conv_possible", True ) ) ); put( "min_scale", dens.get( "min_scale", 0.0 ) )
        for name, v in zip( ( "img_x0", "img_y0", "img_hx", "img_hy", "img_nx", "img_ny" ), dens.get( "geom", [ 0.0 ] * 6 ) ):
            put( name, v )
        grouped = pd.group_rep.is_defined                # ( the tree of aggregates: no aggregation, `Newton2D.cuh` )
        radial = getattr( self, "_radial", None )
        # ( a sink: no aggregation on the card -- its twins go through the tree: `Newton2D.cuh`; a RADIAL integrand runs as a sink of
        #   weight 0 there: the diagonal `m_i / 2 eps` is the sink's coupling, `Cell2D.cuh::finish_radial` )
        sunk = self._sink is not None or radial is not None
        put( "agg_margin", 0.0 if grouped or sunk else self._agg_margin ); put( "agg_gap", self._agg_gap )
        put( "agg_nb_dups", 0 if grouped or sunk else self._agg_nb_dups )
        put( "sink", int( sunk ) ); put( "sink_w", float( self._sink ) if self._sink is not None else 0.0 )
        put( "radial_eps", float( radial.eps ) if radial is not None else 0.0 )
        options = RealTensor[ Axis( ShapeVar( len( _CARD_OPTIONS ) ), name = "num_card_opt" ) ]( np.asarray( opts, dtype = np.float64 ) )

        weights = RealTensor[ pd.num_point ]()
        history = _History( nb_hist = len( _HISTORY ), nb_points = n )
        cell_masses = RealTensor[ pd.num_point ]()
        barycenters = RealTensor[ pd.num_point, pd.dim ]()
        cost        = RealTensor()
        clusters    = IntTensor[ pd.num_point ]()
        stats = RealTensor[ Axis( ShapeVar( len( _STATS ) ), name = "num_stat" ) ]()
        w0 = RealTensor[ pd.num_point ]( pd.weights.raw )
        work = _CardSolveWork()
        pd_expr, pd_kwargs, pd_produced = pd._solver_weights_call()
        limits = "SI( args.inputs.max_vertices ), SI( args.inputs.overflow_warps )"     # ( attributes of the call: one kernel for every n )

        # the density: its tensors, and how the handler hands them over ( `DensityHost2D.cuh` )
        dens_expr, dens_args = card_density_call( dens, d )
        name = { "const": "sdotplan_solve_card_2d", "image": "sdotplan_solve_card_2d_image",
                 "image3": "sdotplan_solve_card_3d_image", "image3p1": "sdotplan_solve_card_3d_image1", "image3p2": "sdotplan_solve_card_3d_image2", "image3p3": "sdotplan_solve_card_3d_image3",
                 "image1": "sdotplan_solve_card_2d_image1", "mesh": f"sdotplan_solve_card_{ d }d_mesh", "codim": "sdotplan_solve_card_2d_codim", "codim3": "sdotplan_solve_card_3d_codim",
                 "gauss": f"sdotplan_solve_card_{ d }d_gauss" }[ dens[ "kind" ] ]

        # GROUPS: the virtual weights of the tree come out too
        groups_produced, group_outs, group_kwargs = None, ", sdot::gpu2d::NoOut{}, sdot::gpu2d::NoOut{}", {}
        if grouped:
            groups_produced = ( RealTensor[ pd.num_point ](), RealTensor[ pd.num_agg ]() )
            group_outs = ", args.outputs.group_vweights_out, args.outputs.group_agg_vweights_out"
            group_kwargs = dict( group_vweights_out = loom.out( groups_produced[ 0 ] ), group_agg_vweights_out = loom.out( groups_produced[ 1 ] ) )

        # the handler is LIGHT ( a few seconds of nvcc ): it turns the call's arguments into `CardSolveArgs` and calls the solve, compiled
        # in a heavy unit of its own once per dimension, density and precision ( `_card_solve_unit`, `gpu/CardSolveArgs.h` )
        # ( `SDOT_CARD_SOLVE_UNIT=0`: the solve instantiated in the call's own unit, as before -- to compare, a unit per call )
        if os.environ.get( "SDOT_CARD_SOLVE_UNIT", "1" ) != "0":
            unit, sym, light_dens = _card_solve_unit( d, dens[ "kind" ], variant, dens_expr, dens_args )
            code = FfiCode.inline(
                f"auto a = sdot::gpu2d::card_solve_args<{ d }>( args.inputs.power_diagram, args.inputs.nu, args.inputs.w0, args.inputs.dups, args.inputs.options, "
                "args.outputs.weights, args.outputs.history, args.outputs.stats, args.outputs.cell_masses, args.outputs.barycenters, "
                "args.outputs.cost, args.outputs.clusters, args.outputs.sorted_weights_out, args.outputs.node_wa_out, args.outputs.node_wb_out, args.outputs.work, "
                f"args.errors, args.allocator, { limits }{ group_outs.replace( 'sdot::gpu2d::NoOut{}', '0' ) } );\n"
                f"    { light_dens }\n"
                f"    sdot::gpu2d::{ sym }( queue, a, dn );",
                sources = [ unit ], externals = [ "eigen" ], allocator = True )
        else:
            code = FfiCode.inline(
                f"sdot::gpu2d::solve<{ variant }>( queue, args.inputs.power_diagram, args.inputs.nu, args.inputs.w0, args.inputs.dups, args.inputs.options, "
                "args.outputs.weights, args.outputs.history, args.outputs.stats, args.outputs.cell_masses, args.outputs.barycenters, "
                "args.outputs.cost, args.outputs.clusters, args.outputs.sorted_weights_out, args.outputs.node_wa_out, args.outputs.node_wb_out, args.outputs.work, "
                f"args.errors, args.allocator, { dens_expr }, { limits }{ group_outs } );",
                includes = [ "sdot/gpu/Newton2D.cuh" ], sources = [ "sdot/sdotplan/Linear.cpp" ], externals = [ "eigen" ], allocator = True )
        loom.ffi_call(
            name,
            code,
            failures = pd._card_failures(),
            power_diagram = pd,
            nu = self._masses,
            w0 = w0,
            dups = self._agg_dups,
            options = options,
            max_vertices = int( pd.card_max_vertices ),
            overflow_warps = int( overflow_warps ),
            **dens_args,
            weights = loom.out( weights ),
            history = loom.out( history, writes = ( [ "rows", "nb_steps", "weights" ] if settings.keep_weights
                                                    else [ "rows", "nb_steps" ] ),
                                capacities = { "nb_steps": int( settings.max_iter ) + 1 } ),
            stats = loom.out( stats ),
            cell_masses = loom.out( cell_masses ),
            barycenters = loom.out( barycenters ),
            cost = loom.out( cost ),
            clusters = loom.out( clusters ),
            work = loom.out( work, capacities = { "nb_facets": card_facet_capacity( n, d ) } ),
            **pd_kwargs,
            **group_kwargs,
        )
        pd._solver_weights_after( pd_produced )
        if groups_produced is not None:
            pd.group_vweights, pd.group_agg_vweights = groups_produced[ 0 ].raw, groups_produced[ 1 ].raw
        self.weights = weights
        self._weights_fit = weights
        self.cell_masses = cell_masses
        self.barycenters = barycenters if pd._periodic is None else RealTensor[ pd.num_point, pd.dim ]( pd.unfold( barycenters.raw ) )
        self.cost = cost
        self._clusters = clusters
        self._read_stats( stats, settings )
        self._read_history( history, settings, pd )
        self._settle_duplicates( settings )
        self._check_converged( settings )

    @staticmethod
    def _start_from_plan( plan, src_dist, impose ):
        """What a previous PLAN provides as a start: `( weights0, what_was_taken_back )`.

        A plan whose number of diracs no longer matches is worthless ( the common case: a stage
        of multi-scale ). It is dropped, but REPORTED -- and if the caller had imposed it
        explicitly through `ot_plan`, we raise, because they believe they are warm-starting and
        are not.

        The CLUSTERS are not taken back: each solve finds them again ( the exact duplicates by a
        hash of the positions, the near-coincident pairs on its own diagrams, from the first
        iteration when the inherited weights already put them past the criterion --
        `sdotplan/Aggregation.h` ). This is where they would go through, should the detection ever
        cost something: `plan.clusters` and the positions it was solved for."""
        n_plan = int( plan.weights.shape[ 0 ] )
        n = int( src_dist.nb_diracs.value )
        if n_plan != n:
            if impose:
                raise ValueError( f"Iterative( ot_plan = ... ): this plan carries { n_plan } weights and the "
                                  f"source has { n } -- it cannot serve as a start. Remove it, "
                                  "or keep an `OtProblem` ( it expires its solution on its own )" )
            return None, f"none ( the kept plan carries { n_plan } weights, the source has { n } )"
        return getattr( plan, "_weights_fit", plan.weights ), "ot_plan"

    def _read_stats( self, stats, settings ):
        #: how the solve went, a dict: `status`, `nb_iter`, `residual`, `nb_diag` ( the power diagrams computed ), timings...
        st = stats.raw
        if loom.is_traced( st ):
            # under a trace ( `jax.jit` ): the numbers are tracers, kept as such -- nothing is read on the host
            self.stats = { name: st[ k ] for k, name in enumerate( _STATS ) }
            self.stats[ "duplicates" ] = self._dup_note
            self.stats[ "warm_start" ] = self._warm_start
            return
        # ( ONE read to the host: a JAX array of the card read item by item is a device op and a sync each -- 15 ms per solve on lmo )
        from loom.tensor.host import to_host
        st = np.asarray( to_host( st ), dtype = np.float64 ).reshape( -1 )
        self.stats = { name: float( st[ k ] ) for k, name in enumerate( _STATS ) }
        self.stats[ "status" ] = _STATUS.get( int( self.stats[ "status" ] ), "?" )
        self.stats[ "it_switch" ] = int( self.stats[ "it_switch" ] )
        self.stats[ "it_double" ] = int( self.stats[ "it_double" ] )
        self.stats[ "start" ] = _START.get( int( self.stats[ "start" ] ), "?" )
        for name in ( "nb_iter", "nb_diag", "nb_backtracks", "nb_overflowed", "nb_cell_lim", "nb_limit_rounds",
                      "lin_nb_hierarchies", "lin_nb_iter", "nb_continuation_steps", "scratch_bytes",
                      "nb_clusters", "nb_aggregated", "nb_duplicates", "nb_polish" ):
            self.stats[ name ] = int( self.stats[ name ] )
        #: THE AGGREGATION ( `sdotplan/Aggregation.h` ), said in words: what was merged, and whether the exact duplicates were
        #: looked for ( `duplicates` ). `residual` is the aggregated problem's residual, `residual_full` the full one's.
        if not settings.aggregate:
            self.stats[ "aggregation" ] = "off"
        elif self.stats[ "nb_clusters" ] == 0:
            self.stats[ "aggregation" ] = "none"
        else:
            self.stats[ "aggregation" ] = ( f"{ self.stats[ 'nb_aggregated' ] } seeds in { self.stats[ 'nb_clusters' ] } clusters "
                                            f"( { self.stats[ 'nb_duplicates' ] } exact duplicates ), re-split in { self.stats[ 'nb_polish' ] } diagrams" )
        self.stats[ "duplicates" ] = self._dup_note
        #: what the warm start provided: `"ot_plan"`, `"weights0"`, or `"none"` ( and why )
        self.stats[ "warm_start" ] = self._warm_start

    def _read_history( self, history, settings, pd ):
        #: one dict per Newton step ( the first is the starting point ): `t` the step length, `residual_l2`,
        #: `max_abs_residual`, `min_measure`, `nb_diag`... and `weights` with `Iterative( keep_weights = True )`
        if loom.is_traced( history.rows.raw ):
            self.history = None                      # under a trace: not read ( it would be a host read of a tracer )
            return
        nb_steps = int( history.nb_steps.value )
        from loom.tensor.host import to_host     # ( one read to the host, as `_read_stats` )
        rows = np.asarray( to_host( history.rows.raw ), dtype = np.float64 )[ :nb_steps ]
        self.history = []
        for s in range( nb_steps ):
            entry = { name: float( rows[ s, k ] ) for k, name in enumerate( _HISTORY ) }
            entry[ "step" ] = int( entry[ "step" ] )
            if settings.keep_weights:
                entry[ "weights" ] = RealTensor[ pd.num_point ]( history.weights.raw[ s ] )
            self.history.append( entry )

    def _check_converged( self, settings ):
        """`OtNotConverged` when the solve ended without meeting its tolerance ( `Iterative( on_failure )` )"""
        if getattr( settings, "on_failure", "raise" ) != "raise" or loom.is_traced( self.stats[ "residual" ] ):
            return
        if not self.converged:
            from .OtProblem import OtNotConverged
            raise OtNotConverged( self )

    # -- what the solution says ----------------------------------------------------------------

    @property
    def converged( self ):
        """Whether the tolerance was reached.

        = Internals

        the test passed -- by the full problem, or by the aggregated one ( `"converged (aggregated)"`: the seeds that the
        doubles cannot separate answer as a cluster, see the module docstring )"""
        return self.stats[ "status" ] in ( "converged", "converged (aggregated)" )

    @property
    def groups( self ):
        """The groups of the plan ( `sdot.Groups`: seeds that share a cell and split it, `Iterative( duplicates = "split" )` ), else `None`.

        = Internals

        The TREE OF AGGREGATES of the solve ( `groups.Groups`: the separations of scales of the positions, or the clusters of the
        aggregation as `_split_groups` makes them ), with the precise virtual weights it found -- `PowerDiagram( positions,
        plan.weights, groups = plan.groups )` is the diagram of the plan. `None` without aggregates, with `duplicates = "merge"`,
        or where the groups could not be made ( traced positions, a periodicity )."""
        return getattr( self, "_groups", None )

    @property
    def clusters( self ):
        """Which cluster each dirac belongs to ( `[ n ]`, the smallest index of its cluster ) when diracs too close to be separated were merged, else `None`.

        = Internals

        Which CLUSTER each dirac belongs to -- `[ n ]`, the smallest index of its cluster ( itself when it is alone ) -- or
        `None` when none was merged.

        `None` is the common case and it means "the weights suffice". As soon as there are clusters, the solver's masses of
        the members are only within the floor of the doubles, an exact duplicate's cell being empty -- see the module docstring
        and README § 23.11; with `duplicates = "split"` the plan's GROUPS then split them exactly ( `groups`, which supersedes
        this attribute: kept for what reads it )."""
        if getattr( self, "_groups", None ) is not None:
            return self._clusters                        # ( the solver writes the representatives of the groups )
        nb = self.stats[ "nb_clusters" ]
        if not loom.is_traced( nb ) and int( nb ) == 0:
            return None
        return self._clusters

    @property
    def target_masses( self ) -> Tensor:
        """The mass each cell must reach ( `[ n ]` ): the masses of the diracs, normalized.

        = Internals

        `nu`: the target mass of each cell ( the masses of the diracs, normalized, then rescaled
        to what the domain contains -- see `sdotplan/Solve.h` )"""
        if getattr( self, "_sink", None ) is not None or getattr( self, "_radial", None ) is not None:
            return self._masses                          # partial or radial: the masses of the diracs themselves ( no rescaling )
        return self._masses * ( self.stats[ "domain_mass" ] / float( self._masses.sum() ) )

    def residual( self, weights = None ) -> Tensor:
        """The mass error of each cell, `[ n ]`, at the weights of the plan ( or at `weights` ). Costs one more power diagram.

        = Internals

        `measure_i( weights ) - nu_i` -- ZERO at the sought point, DIFFERENTIABLE with respect to
        `weights` ( see `PowerDiagram.measures` ). One more diagram: it is a diagnostic tool, not
        an output of the solve ( `cell_masses` is )."""
        if weights is None:
            return self.power_diagram().measures - self.target_masses
        return self.power_diagram( weights ).measures - self.target_masses

    def _groups_for( self, problem, settings, warm, periodicity = None ):
        """THE TREE OF AGGREGATES OF A SOLVE ( `duplicates = "split"`, `groups.py` ): that of the plan it starts from when the positions
        are the same ( its precise virtual weights with it ), found otherwise ( `groups.find_groups`, `Tuning( aggregation_kappa )`:
        the separations of scales of the positions, the exact duplicates included ) -- `None` when there is none. The hash of the
        positions is kept for the aggregation's inputs ( one per solve ).

        WITH A PERIODICITY, the tree of the seeds as the diagram folds them ( `groups.find_periodic_groups`: each group with the map
        of its representative, so that a cluster close through the torus only is folded in one piece )."""
        from . import groups as grp
        pos = getattr( problem.source.positions, "raw", problem.source.positions )
        P = grp._host( pos )
        kappa = getattr( settings.tuning, "aggregation_kappa", grp.KAPPA )
        if periodicity is not None:
            from .periodicity import setup_for
            ps, F = setup_for( P, problem.target.periodic_support(), periodicity )
            F = grp._host( F )
            self._tree_positions = F
            plan = settings.ot_plan if settings.ot_plan is not None else warm
            if plan is not None and getattr( plan, "groups", None ) is not None:
                old = getattr( plan, "_tree_positions", None )
                if old is not None and np.array_equal( old, F ):
                    return plan.groups
            self._dup_hash = exact_duplicates( F )
            g, straddling = grp.find_periodic_groups( P, ps, kappa = kappa, duplicates = self._dup_hash )
            if straddling and not ps.translation_only:
                raise NotImplementedError( f"periodicity: { straddling } clusters of seeds close through the edge of the fold only, with a "
                                           "group of rotations or symmetries -- not folded in one piece yet ( a lattice of translations is )" )
            if straddling:
                self._group_note = f"{ straddling } groups across the edge of the periodic fold, folded in one piece"
                self._tree_positions = grp._host( ps.fold( P, g.rep )[ 0 ] )
            return g
        self._tree_positions = P                         # ( what the tree is read from: a plan's problem may have new positions since )
        plan = settings.ot_plan if settings.ot_plan is not None else warm
        if plan is not None and getattr( plan, "groups", None ) is not None:
            old = getattr( plan, "_tree_positions", None )
            if old is not None and np.array_equal( old, P ):
                return plan.groups
        self._dup_hash = exact_duplicates( P )
        return grp.find_groups( P, kappa = kappa, duplicates = self._dup_hash )

    def _settle_duplicates( self, settings ):
        """THE CONVENTION FOR THE MERGED SEEDS ( `Iterative( duplicates = ... )` ): `"split"`, the groups and their own masses
        ( solved with them, `sdotplan/Groups.h`, or after the aggregation, `_split_groups` ), or `"merge"`, the merged cell shared
        ( `_share_duplicates` )"""
        self._groups, self._group_pd = None, None
        if getattr( self, "_solver_groups", None ) is not None:
            self._adopt_solver_groups()
            return
        if getattr( settings, "duplicates", "split" ) == "merge":
            self._share_duplicates()
        else:
            self._split_groups( settings )

    def _adopt_solver_groups( self ):
        """the tree the solver ran on ( `sdotplan/Groups.h` ): the plan's `groups` with the virtual weights it found, its diagram, and
        the counters of the aggregation said in terms of groups"""
        g0, pd = self._solver_groups, self._pd
        self._groups = g0.with_virtual_weights( *pd._given_virtual_weights() )
        self._group_pd = pd
        if loom.is_traced( self.stats.get( "status", 0 ) ):
            return
        g = self._groups
        members = np.flatnonzero( g.parent >= 0 )
        nb = g.nb_groups
        self.stats.update( nb_clusters = nb, nb_aggregated = len( members ), nb_duplicates = int( ( g.site != np.arange( len( g.site ) ) ).sum() ) )
        self.stats[ "groups" ] = f"{ nb } groups of { len( members ) } seeds ( { g.nb_aggregates } aggregates, depth { g.depth } ), solved with the diagram"
        if getattr( self, "_group_note", None ):
            self.stats[ "groups" ] += f" ( { self._group_note } )"
        self.stats[ "aggregation" ] = f"{ len( members ) } seeds in { nb } groups ( { self.stats[ 'nb_duplicates' ] } exact duplicates ), solved with their pieces"

    #: the polish of the groups ( `_split_groups` ): its Newton steps at most, and the halvings of a step that does not decrease
    GROUP_MAX_ITER = 12
    GROUP_MAX_HALVINGS = 8
    #: ... and where it stops: the members' residual relative to the largest target ( the rounding of the cells is ~1e-16 )
    GROUP_RTOL = 1e-13

    def _split_groups( self, settings ):
        """THE GROUPS OF A CONVERGED SOLVE, each member given its own mass ( `Iterative( duplicates = "split"` ) after the aggregation ).

        The solver merged what the doubles cannot separate ( `clusters`: close pairs and exact duplicates, `sdotplan/Aggregation.h` ):
        each cluster's mass is right, its members' only to the floor ( an exact duplicate's cell even empty ). Each cluster becomes
        a ROOT AGGREGATE of a tree ( `groups.Groups.from_rep`: its exact duplicates an aggregate of their own inside it ), whose cell
        its members split -- each plane in the frame of their lowest common aggregate -- and a Newton on the virtual weights gives
        every member its mass: the outer weights stay the solver's, and each step is the inner levels of `sdotplan/Groups.h`
        ( `groups.TreeSystem`: a dense block per aggregate, a level at a time ), from the derivatives of the members' masses
        ( `PowerDiagram.hessian_rows` with groups ). The fans of the duplicates are centred on the barycentre of their site's cell
        ( the solver's: the duplicates' cells are empty, the first of a site holds its cell ), inside it whatever the weights.

        After it: `weights` ( `groups.py`'s: the outer weights, and the virtual ones of the duplicates ), `groups` ( with the
        precise virtual weights: `PowerDiagram( positions, plan.weights, groups = plan.groups )` redraws the plan ), `cell_masses` and
        `barycenters` per member ( the barycentres of the pieces ), `stats[ "residual_full" ]` the full residual. The cost is the
        solver's ( that of the merged cells ). Only on readable positions, and not with a periodicity ( the solver groups the folded
        seeds itself, `_groups_for` ): the floor otherwise."""
        from . import groups as grp
        if loom.is_traced( self.stats.get( "nb_clusters", 0 ) ) or not self.converged:
            return
        pos = self.problem.source.positions
        pos_raw = getattr( pos, "raw", pos )
        w_raw = self._weights_fit.raw
        if loom.is_traced( pos_raw ) or loom.is_traced( w_raw ):
            return
        if self._pd._periodic is not None:               # ( the solver groups the folded seeds itself: `_groups_for` )
            return
        cl = self.clusters
        if cl is None:
            return
        P = grp._host( pos_raw )
        n = P.shape[ 0 ]
        rep = np.asarray( grp._host( cl ), dtype = np.int64 ).reshape( -1 )
        # the clusters as roots, the separations of scales inside them as nested aggregates ( `find_groups` )
        sets = [ np.flatnonzero( rep == r ) for r in np.unique( rep[ rep != np.arange( n ) ] ) ]
        hashed = getattr( self, "_exact_dups", None ) or ( np.zeros( 0, dtype = np.int64 ), ) * 2     # ( the aggregation's hash )
        auto = grp.find_groups( P, kappa = getattr( settings.tuning, "aggregation_kappa", grp.KAPPA ), duplicates = hashed )
        if auto is not None:
            below = [ [] for _ in range( auto.nb_aggregates ) ]
            for i in np.flatnonzero( auto.parent >= 0 ):
                a = auto.parent[ i ]
                while a >= 0:
                    below[ a ].append( int( i ) )
                    a = auto.agg_parent[ a ]
            sets += [ b for a, b in enumerate( below ) if auto.outer[ a ] > 0 and ( rep[ b ] == rep[ b[ 0 ] ] ).all() ]
        g = grp.Groups.from_sets( sets, P, apex = grp._host( self.barycenters.raw ) )
        W = grp._host( w_raw ).reshape( -1 )
        W = W[ g.site ]                                  # ( the outer weights: a duplicate's is its site's, not the solver's emptied one )
        nu = grp._host( self.target_masses.raw ).reshape( -1 )
        members = np.flatnonzero( g.parent >= 0 )

        def diagram( x, ts ):
            gx = g.with_virtual_weights( *ts.virtual_weights( x ) )
            return PowerDiagram( pos_raw, W, distribution = self.problem.target, kernel_dtype = _after_kernel( settings ), memory = 0,
                                 sink_weight = self._sink, radial_func = getattr( self, "_radial", None ), groups = gx ), gx

        pd = PowerDiagram( pos_raw, W, distribution = self.problem.target, kernel_dtype = _after_kernel( settings ), memory = 0,
                           sink_weight = self._sink, radial_func = getattr( self, "_radial", None ), groups = g )
        counts, ids, vals = pd.hessian_rows( items = members )
        ts = grp.TreeSystem( g, members, counts, ids, vals )
        x = ts.slots_of( W )                             # ( the virtual weights from the solver's: close doubles, exact differences )
        pd, gx = diagram( x, ts )
        m = grp._host( pd.measures.raw ).reshape( -1 )
        err = np.abs( m - nu )[ members ].max()
        floor = self.GROUP_RTOL * float( nu.max() )
        nb_diag = 2
        for it in range( self.GROUP_MAX_ITER ):
            if err <= floor:
                break
            if it:                                       # ( the jacobian of the current diagram )
                counts, ids, vals = pd.hessian_rows( items = members )
                ts = grp.TreeSystem( g, members, counts, ids, vals )
            D = ts.step( nu - m, np.zeros( n ) )
            # damped: the step is halved until the members' residual decreases ( a piece must not empty )
            t = 1.0
            for _ in range( self.GROUP_MAX_HALVINGS ):
                x_t = x + t * D
                pd_t, g_t = diagram( x_t, ts )
                m_t = grp._host( pd_t.measures.raw ).reshape( -1 )
                nb_diag += 1
                err_t = np.abs( m_t - nu )[ members ].max()
                if err_t < err:
                    break
                t /= 2
            else:
                break
            x, pd, gx, m, err = x_t, pd_t, g_t, m_t, err_t

        #: the GROUPS of the plan ( `groups.py` ): the clusters, as the diagram splits them -- `None` without clusters
        self._groups = gx
        self._group_pd = pd
        ax = self._pd.num_point
        self.weights = RealTensor[ ax ]( ts.weights( x ) )
        self.cell_masses = RealTensor[ ax ]( m )
        d = int( pd.dim_count )
        mom = pd.moments_of( [ *range( d ), d + 1 ] )
        mass = grp._host( mom[ d ].raw ).reshape( -1 )
        first = np.stack( [ grp._host( mom[ c ].raw ).reshape( -1 ) for c in range( d ) ], axis = 1 )
        bar = np.where( mass[ :, None ] > 0, first / np.where( mass > 0, mass, 1.0 )[ :, None ], P )
        self.barycenters = RealTensor[ ax, self._pd.dim ]( bar )
        self.stats[ "residual_full" ] = float( np.abs( m - nu ).max() )
        self.stats[ "nb_group_diag" ] = nb_diag
        self.stats[ "groups" ] = f"{ g.nb_groups } groups of { len( members ) } seeds, split to { err :.1e} in { nb_diag } diagrams"

    def _share_duplicates( self ):
        """THE CONVENTION FOR EXACT DUPLICATES, on the solver's outputs: the duplicates of a dirac are ONE dirac ( the mass of the
        cluster, the merged cell ), which each member shares in proportion to its own mass -- `cell_masses[ i ] = M nu_i / sum nu`,
        `barycenters[ i ]` the barycenter of the merged cell, for every member. The solver itself left the cell of a duplicate empty
        ( `w_dup = w_rep - gap`, `sdotplan/Aggregation.h` ) and the merged cell to its representative: the weights stay those, the
        only ones a `PowerDiagram` can draw. Only the duplicates found on the host ( not under `jax.jit` ); see
        `_attach_derivatives` for the derivatives that go with these values."""
        found = getattr( self, "_exact_dups", None )
        if found is None:
            return
        keep, inv, members = _duplicate_layout( int( self.cell_masses.shape[ 0 ] ), *found )
        nu = self._masses.raw
        mk = _cluster_sum( self.cell_masses.raw, members )
        self.cell_masses = RealTensor[ self._pd.num_point ]( mk[ inv ] * nu / _cluster_sum( nu, members )[ inv ] )
        self.barycenters = RealTensor[ self._pd.num_point, self._pd.dim ]( self.barycenters.raw[ keep[ inv ] ] )

    # -- the derivative ---------------------------------------------------------------------------

    def _attach_derivatives( self, problem, settings ):
        """THE DERIVATIVE OF THE SOLVE, by the implicit function theorem -- `self` was solved on DETACHED inputs ( the
        C++ solve has no adjoint ), `problem` carries the live ones.

        At the fitted weights `w`, `F( w, p, nu, rho ) = m( w, p, rho ) - nu_eff` vanishes, `nu_eff = nu * sum( m ) / sum( nu )`
        being the target masses rescaled to what the domain holds of the density ( `sum( m )` does not depend on `w`: the
        cells tile the domain ). Its jacobian with respect to `w` is the laplacian `L` of the Laguerre graph, so
        `dw = - L^-1 ( d_p F dp + d_rho F drho - d nu_eff )`. That is written as ONE NEWTON STEP with the jacobian frozen:

            w_live = w - L^-1 F( w_live ... )          ( value: `w`, since `F( w ) = 0` )

        where `F` is built from the differentiable `PowerDiagram.measures` ( the derivative with respect to the seeds and the
        density ) and `L^-1` is `PowerDiagram.laplacian_solve` ( differentiable with respect to its right-hand side ONLY: the
        derivative of `L` multiplies `F( w ) = 0` ). Nothing in here is specific to a framework: it is all `loom.ffi_call`.

        What is then differentiable: `weights`, and `cell_masses` ( the masses of the live diagram at those weights ), and with
        them, through the moments of the density over the cells ( `PowerDiagram.moment`, differentiable like `measures` ):

          * the BARYCENTERS, `first_i / mass_i` at the live weights, so with their implicit derivative;
          * the COST, written as the DUAL functional `D = sum_i int_{cell_i} |x - p_i|^2 rho + sum_i w_i ( nu_i - m_i )`.
            At the fitted weights `D` equals the cost and `d D / d w = nu - m` vanishes: differentiating `D` with the live weights
            therefore gives the ENVELOPE derivative ( `2 m_i ( p_i - b_i )` for the seeds, `w_i` for the masses, `int psi d rho` for the
            density ) without any of it written down, and the live weights' own derivative multiplies zero.

        The moments are closed forms where the density has them -- constant pieces, a `Mesh`, gaussians in 2D and 3D, the balls
        of a partial transport -- and so are their adjoints ( `exact_moments`, `diagram/Moments.h` ): the derivatives are then
        those of the values the solver returns. Elsewhere ( a pointwise density ) they are those of the adaptive quadrature of
        `PowerDiagram.moment`.

        EXACT DUPLICATES ( diracs at the very same position ): the plan is NOT differentiable there -- moving one duplicate cuts
        the merged cell along the direction of the move, so the directional derivative is not linear in it. The CONVENTION
        ( `_share_duplicates` for the values ): a cluster of duplicates is ONE dirac, at the mean of the positions weighted by
        the masses ( which IS their position ), of mass `nu_c = sum nu_i`. The diagrams here are built on that merged cloud ( two
        equal seeds would make the cells and the laplacian degenerate ), and the results go back to the members:

          * `weights`: the cluster's, for each member ( plus the solver's constant gap of a duplicate, `w_dup = w_rep - gap` );
          * `barycenters`: the merged barycenter `b_c` for each member;
          * `cell_masses`: `m_c nu_i / nu_c`, the merged cell shared in proportion to the masses;
          * `cost`: that of the merged problem -- so `d cost / d p_i = ( nu_i / nu_c ) 2 m_c ( p_i - b_c ) = 2 m_i ( p_i - b_c )`
            ( the envelope formula of `cost_and_position_grad`, member by member ), and `d cost / d nu_i` is the cluster's.

        In other words the derivatives are those of the merged problem, composed with `p_c = sum nu_i p_i / nu_c` and
        `nu_c = sum nu_i`. The duplicates are those found on the host ( `exact_duplicates` ): positions only known under a trace
        ( `jax.jit` ) are not checked, and their duplicates keep the degenerate derivative."""
        if getattr( self, "_groups", None ) is not None:
            return self._attach_split_derivatives( problem, settings )
        src, dst = problem.source, problem.target
        fit = self._weights_fit
        ax = self._pd.num_point
        kd = _after_kernel( settings )
        per = _periodicity_of( problem )
        sk = self._sink
        rf = getattr( self, "_radial", None )
        frozen_pos, live_pos, fit_w, nu_raw = self.problem.source.positions.raw, src.positions.raw, fit.raw, src.weights.raw

        # EXACT DUPLICATES: the diagrams are built on the merged cloud ( see the docstring ), `axc` its points
        layout = None
        if not loom.is_traced( frozen_pos ):
            from loom.tensor.host import to_host
            P = np.asarray( to_host( frozen_pos ), dtype = np.float64 )
            dup, rep = exact_duplicates( P.reshape( P.shape[ 0 ], -1 ) )
            if len( dup ):
                layout = _duplicate_layout( P.shape[ 0 ], dup, rep )
        axc = ax
        if layout is not None:
            keep, inv, members = layout
            axc = Axis( ShapeVar( len( keep ) ), name = "num_point" )
            nu_raw = _cluster_sum( nu_raw, members )
            # `p_c = p_rep + sum_i ( nu_i / nu_c ) ( p_i - p_rep )`: the value of `p_rep` exactly, the derivative of the weighted mean
            p_rep = live_pos[ keep ]
            ext_p = loom.ops( live_pos ).concatenate( [ live_pos, live_pos[ :1 ] * 0 ], axis = 0 )
            ext_nu = loom.ops( src.weights.raw ).concatenate( [ src.weights.raw, src.weights.raw[ :1 ] * 0 ], axis = 0 )
            for r in members[ 1: ]:
                p_rep = p_rep + ( ext_nu[ r ] / nu_raw )[ :, None ] * ( ext_p[ r ] - live_pos[ keep ] )
            gap = fit_w - fit_w[ keep[ inv ] ]       # the solver's constant gap of the duplicates ( zero elsewhere )
            frozen_pos, live_pos, fit_w = frozen_pos[ keep ], p_rep, fit_w[ keep ]

        on_card = getattr( loom.resolved_device(), "is_cuda_gpu", False )
        if layout is None and on_card:
            # on a card, the solver's own diagram at the fitted weights: its tree was built with it -- under a `jit` too, where a
            # diagram built here on traced seeds would have none, and the card's laplacian solve needs one
            frozen = self.power_diagram()
        else:
            # ( on a card, the merged cloud's tree, built here: the weights may be traced, the card's laplacian solve needs one )
            from .AaBsp import AaBsp, builds_on_card
            acc = AaBsp( frozen_pos, fit_w ) if on_card and per is None and builds_on_card( frozen_pos ) else None
            frozen = PowerDiagram( frozen_pos, fit_w, accelerator = acc, distribution = self.problem.target, kernel_dtype = kd, memory = 0,
                                   periodicity = per, sink_weight = sk, radial_func = rf )
        # A TREE for the live diagrams too: their seeds are traced, and without one they would be the plain O( n^2 ) diagram
        # ( `diagram_class_for`: 14 s for the gradient of the cost at 1e5 seeds on the Mac, 0.4 s with it ). On a card, the card
        # builds it from the live positions; on the CPU, from the frozen ones ( the same values ) when they are readable, EVALUATED
        # here ( `concrete_eval` ) -- under a `jit` they are not, and the diagrams stay plain. Not with a periodicity ( the tree
        # of a periodic diagram is that of its folded seeds )
        from .AaBsp import AaBsp, builds_on_card
        live_tree = on_card and per is None and builds_on_card( live_pos )
        host_pos = None
        if not on_card and per is None and not loom.is_traced( frozen_pos ):
            from loom.tensor.host import to_host
            host_pos = np.asarray( to_host( frozen_pos ), dtype = np.float64 )

        def live_accelerator( w ):
            if live_tree:
                return AaBsp( live_pos, w )
            if host_pos is None:
                return None
            with loom.concrete_eval():
                return AaBsp( host_pos )
        nu = RealTensor[ axc ]( nu_raw )
        if layout is None and not _traced( src.positions ) and not _traced( problem.target ):
            # only the masses are live: the measures are a constant, the solver's ( their sweep would add nothing to the derivative )
            m = RealTensor[ axc ]( self.cell_masses.raw )
        else:
            live = PowerDiagram( live_pos, fit_w, accelerator = live_accelerator( fit_w ), distribution = dst,
                                 kernel_dtype = kd, memory = 0, periodicity = per, sink_weight = sk, radial_func = rf )
            m = RealTensor[ axc ]( live.measures.raw )
        # ( partial: no rescaling -- the sink takes the rest of the density; radial: the masses are not a partition )
        residual = m - nu if sk is not None or rf is not None else m - nu * ( m.sum() / nu.sum() )
        step = RealTensor[ axc ]( frozen.laplacian_solve( residual.raw, linear_solver = settings.tuning.linear_solver ).raw )
        weights = RealTensor[ axc ]( fit_w ) - step
        # ( back to the members of the clusters )
        self.weights = weights if layout is None else RealTensor[ ax ]( weights.raw[ inv ] + gap )

        def outputs():
            """the other outputs, on the live diagram at the live weights ( `_defer`: computed when one of them is read )"""
            at = PowerDiagram( live_pos, weights.raw, accelerator = live_accelerator( weights.raw ), distribution = dst,
                               kernel_dtype = kd, memory = 0, periodicity = per, sink_weight = sk, radial_func = rf )
            m = RealTensor[ axc ]( at.measures.raw )

            # the moments at the live weights: `first_c`, `second`, and the mass by the SAME quadrature
            d = int( at.dim_count )
            mom = at.moments_of( range( d + 2 ) )        # ( one call, forward and backward: `PowerDiagram.moments_of` )
            first = [ RealTensor[ axc ]( mom[ c ].raw ) for c in range( d ) ]
            second = RealTensor[ axc ]( mom[ d ].raw )
            mass = RealTensor[ axc ]( mom[ d + 1 ].raw )
            # the moments are those of the cells around the FOLDED seeds ( periodicity ): the cost reads the same positions
            folded = live_pos if per is None else at._periodic.fold( live_pos, at._periodic.together )[ 0 ]
            pos = [ RealTensor[ axc ]( folded[ :, c ] ) for c in range( d ) ]
            pp = sum( ( p * p for p in pos[ 1: ] ), pos[ 0 ] * pos[ 0 ] )
            px = sum( ( p * f for p, f in zip( pos[ 1: ], first[ 1: ] ) ), pos[ 0 ] * first[ 0 ] )
            nu_eff = nu if sk is not None or rf is not None else nu * ( m.sum() / nu.sum() )
            cost = ( second - 2 * px + pp * mass ).sum() + ( weights * ( nu_eff - m ) ).sum()

            # an empty cell keeps its seed as barycenter ( there is nothing else to say )
            ops = loom.ops( mass.raw )                    # ( the framework of the moments, not the default one )
            full = ops.stack( [ ops.where( mass.raw > 0, f.raw / ops.where( mass.raw > 0, mass.raw, 1.0 ), p.raw ) for f, p in zip( first, pos ) ], axis = 1 )
            if per is not None:
                full = at.unfold( full )

            if layout is None:
                # ( `_live_diagram`: `sphere_areas`, read from it when asked -- the derivative goes through `weights` )
                return dict( cost = cost, cell_masses = m, barycenters = RealTensor[ ax, self._pd.dim ]( full ), _live_diagram = at )
            return dict( cost = cost, cell_masses = RealTensor[ ax ]( m.raw[ inv ] * src.weights.raw / nu_raw[ inv ] ),
                         barycenters = RealTensor[ ax, self._pd.dim ]( full[ inv ] ) )
        self._defer( outputs, ( "cost", "cell_masses", "barycenters", "_live_diagram" ) )

    #: the outputs of `_defer` not computed yet: name -> a function that gives it
    _lazy_outputs = {}

    def _defer( self, outputs, names ):
        """`names` computed by `outputs()` ( a dict ) when one of them is first read ( `__getattr__` ): under a `jit` that reads none
        of them ( the weights alone ), their sweeps never enter the program -- XLA could not drop them, the run-time error check of
        a kernel ( a `jax.debug.callback` ) keeps it alive. They are computed in the framework of the solve."""
        from loom.drivers import framework_defaults
        framework = framework_defaults.framework()
        done = {}
        def get( name ):
            if not done:
                with framework_defaults.using( framework ):
                    done.update( outputs() )
            return done.get( name )
        for name in names:
            self.__dict__.pop( name, None )
        self._lazy_outputs = { **self._lazy_outputs, **{ name: ( lambda name = name: get( name ) ) for name in names } }

    def _map_output( self, name, f ):
        """`name = f( name )`, when it is computed if it is deferred ( `_defer` )"""
        lazy = self._lazy_outputs
        if name in lazy:
            g = lazy[ name ]
            self._lazy_outputs = { **lazy, name: lambda: f( g() ) }
        else:
            setattr( self, name, f( getattr( self, name ) ) )

    def __getattr__( self, name ):
        # ( only for what is not found: a deferred output, computed now and kept )
        lazy = self.__dict__.get( "_lazy_outputs", {} )
        if name not in lazy:
            raise AttributeError( f"'{ type( self ).__name__ }' object has no attribute '{ name }'" )
        value = lazy[ name ]()
        self._lazy_outputs = { k: v for k, v in lazy.items() if k != name }
        setattr( self, name, value )
        return value

    def _attach_split_derivatives( self, problem, settings ):
        """THE DERIVATIVE OF A PLAN WITH GROUPS ( `duplicates = "split"`: a tree of aggregates ), by the implicit function theorem
        level by level, as Newton solved it ( `sdotplan/Groups.h` ) -- one Newton step with the jacobian frozen, `x_live = x + J^-1 b`,
        `b = nu - m` the residual of the LIVE grouped diagram ( each member through its own position ), `x` the solver's slots:

          * THE ROOTS: `PowerDiagram.laplacian_solve` of the grouped diagram, the laplacian of the facets between roots, `b` summed
            over each root;
          * THE AGGREGATES, a level at a time: the frozen dense block of each one ( `groups.TreeSystem`, from `hessian_rows` ), on the
            sums of `b` over its children and the facets out of them at the steps already known. The virtual diracs of the
            duplicates follow their site, their directions are FROZEN: the derivative is the one along the split chosen.

        Then the outputs on the grouped diagram at the live slots: `cell_masses` and the barycentres of the PIECES, and the cost
        ( the dual functional of the SITES -- the distinct positions, `Groups.sites` -- plus the members' offsets from their site:
        see below ), whose derivative with respect to a member's position is `2 m_i ( p_i - b_i )`, the barycentre of its own piece --
        the duplicates' gradients differ, and a descent separates them. The weights' terms are written on the slots ( `TreeSystem.
        slot_sum` ): a root's residuals summed before they meet its weight, as the precise planes need. A site moved as a whole is
        differentiated exactly; one duplicate moved alone sees its neighbours' facets as the mean of the one-sided derivatives
        ( `diagram::scatter_cell_grad` )."""
        from . import groups as grp
        src, dst = problem.source, problem.target
        g = self._groups
        gpd = self._group_pd
        ax = self._pd.num_point
        kd = _after_kernel( settings )
        sk = self._sink
        rf = getattr( self, "_radial", None )
        n = len( g.parent )
        live_pos = src.positions.raw
        nu = src.weights.raw
        # ( one of them a constant: in the framework of the other -- Torch's operations take no numpy )
        if isinstance( live_pos, np.ndarray ) and not isinstance( nu, np.ndarray ):
            live_pos = grp._arr( nu, live_pos )
        elif isinstance( nu, np.ndarray ) and not isinstance( live_pos, np.ndarray ):
            nu = grp._arr( live_pos, nu )

        # the frozen levels, the solver's slots
        members = np.flatnonzero( g.parent >= 0 )
        # ( the backend's rows and gathers: the same under a `jit`, where the diagram is known only in the program )
        ts = grp.TreeSystem.from_rows( g, members, *gpd.hessian_rows( items = members, host = False ) )
        x0 = ts.slots_of( gpd.weights.raw.reshape( -1 ), g.seed_v, g.agg_v )

        # A TREE for each diagram below, built on the host positions: under a trace ( `jax.jit` ), a diagram without one is the plain
        # O( n^2 ) diagram ( `diagram_class_for` ) -- a minute per sweep at 1e5 seeds on a card. The groups were found on readable
        # positions ( `_groups_for` ): the tree is EVALUATED on them ( `concrete_eval` ), its order readable as the groups need it
        from .AaBsp import AaBsp
        frozen_pos = self.problem.source.positions.raw
        host_pos = None if loom.is_traced( frozen_pos ) else np.asarray( grp._host( frozen_pos ), dtype = np.float64 )

        def tree( rows = None ):
            if host_pos is None:
                return None
            with loom.concrete_eval():
                return AaBsp( host_pos if rows is None else host_pos[ rows ] )

        def grouped( x, at_pos = live_pos ):
            gg = g.with_virtual_weights( *ts.virtual_weights( x ) )
            return PowerDiagram( at_pos, ts.outer( x ), accelerator = tree(), distribution = dst, kernel_dtype = kd, memory = 0, sink_weight = sk,
                                 radial_func = rf, groups = gg )

        # ONE FROZEN NEWTON STEP: the roots, then the aggregates
        x0f = loom.array( x0 ) if not isinstance( live_pos, np.ndarray ) else x0
        m0 = grouped( x0f ).measures.raw
        b = ( nu - m0 ) if sk is not None or rf is not None else ( nu * ( m0.sum() / nu.sum() ) - m0 )
        D = gpd.laplacian_solve( b, linear_solver = settings.tuning.linear_solver ).raw * grp._arr( m0, ts.root_slot.astype( np.float64 ) )
        x1 = x0f + ts.step( b, D )

        self.weights = RealTensor[ ax ]( ts.weights( x1 ) )

        def outputs():
            """THE OUTPUTS, on the grouped diagram at the live slots ( `_defer`: computed when one of them is read )"""
            at = grouped( x1 )
            m = RealTensor[ ax ]( at.measures.raw )
            d = int( at.dim_count )
            mom = at.moments_of( [ *range( d ), d + 1 ] )
            first = [ RealTensor[ ax ]( mom[ c ].raw ) for c in range( d ) ]
            mass = RealTensor[ ax ]( mom[ d ].raw )
            pos = [ RealTensor[ ax ]( live_pos[ :, c ] ) for c in range( d ) ]

            # THE COST, as the sites' dual functional at the mean `p_s` of their members' positions ( weighted by the masses: the
            # value of their position ), plus what the members' own positions add, `eps_i = p_i - p_s` ( zero ):
            # `int_{piece_i} |x - p_i|^2 = int_{piece_i} |x - p_s|^2 - 2 eps_i . ( first_i - m_i p_s ) + |eps_i|^2 m_i`. Its
            # derivative is the envelope one member by member, `2 m_i ( p_i - b_i )` with the barycentre of the piece -- which the
            # dual functional of the members alone would only give for a site moved as a whole ( its neighbours see a duplicate's
            # facets through the mean of the one-sided derivatives )
            keep, gs = g.sites()
            dup = np.flatnonzero( g.site != np.arange( n ) )
            keep_, inv, groups_of = _duplicate_layout( n, dup, g.site[ dup ] )
            nu_s = _cluster_sum( nu, groups_of )
            ops = loom.ops( live_pos )
            nu_ext = ops.concatenate( [ nu, nu[ :1 ] * 0 ], axis = 0 )
            p_ext = ops.concatenate( [ live_pos, live_pos[ :1 ] * 0 ], axis = 0 )
            p_site = live_pos[ keep ]
            for r in groups_of[ 1: ]:
                p_site = p_site + ( nu_ext[ r ] / nu_s )[ :, None ] * ( p_ext[ r ] - live_pos[ keep ] )
            axs = Axis( ShapeVar( len( keep ) ), name = "num_point" )
            sv1, av1 = ts.virtual_weights( x1 )
            W1 = ts.outer( x1 )
            if gs is not None:
                _, gs = g.with_virtual_weights( sv1, av1 ).sites()
            sd = PowerDiagram( p_site, W1[ keep ], accelerator = tree( keep ), distribution = dst, kernel_dtype = kd, memory = 0, sink_weight = sk, radial_func = rf, groups = gs )
            ms = RealTensor[ axs ]( sd.measures.raw )
            ms_ = sd.moments_of( range( d + 2 ) )
            fs = [ RealTensor[ axs ]( ms_[ c ].raw ) for c in range( d ) ]
            ss = RealTensor[ axs ]( ms_[ d ].raw )
            qs = RealTensor[ axs ]( ms_[ d + 1 ].raw )
            ps = [ RealTensor[ axs ]( p_site[ :, c ] ) for c in range( d ) ]
            nus = RealTensor[ axs ]( nu_s )
            nus_eff = nus if sk is not None or rf is not None else nus * ( ms.sum() / nus.sum() )
            pp = sum( ( p * p for p in ps[ 1: ] ), ps[ 0 ] * ps[ 0 ] )
            px = sum( ( p * f for p, f in zip( ps[ 1: ], fs[ 1: ] ) ), ps[ 0 ] * fs[ 0 ] )
            dual = ( RealTensor[ ax ]( x1 ) * RealTensor[ ax ]( ts.slot_sum( ( nus_eff - ms ).raw, rows = keep ) ) ).sum()
            cost = ( ss - 2 * px + pp * qs ).sum() + dual
            at_site = [ RealTensor[ ax ]( p_site[ inv, c ] ) for c in range( d ) ]
            for c in range( d ):
                e = pos[ c ] - at_site[ c ]
                cost = cost + ( -2 * e * ( first[ c ] - mass * at_site[ c ] ) + e * e * mass ).sum()
            ops = loom.ops()
            barycenters = RealTensor[ ax, self._pd.dim ]( ops.stack( [ ops.where( mass.raw > 0, f.raw / ops.where( mass.raw > 0, mass.raw, 1.0 ), p.raw ) for f, p in zip( first, pos ) ], axis = 1 ) )
            return dict( cost = cost, cell_masses = m, barycenters = barycenters )
        self._defer( outputs, ( "cost", "cell_masses", "barycenters" ) )

    @property
    def sphere_areas( self ):
        """With a sink ( partial transport ): the measure of the sphere inside each cell, where the target is not zero -- a length in
        2D, an area in 3D, `[ n ]` ( `PowerDiagram.sphere_areas` ). What a surface energy counts: differentiable with respect to the
        positions and the masses of the diracs when they are traced, through the weights ( the implicit function theorem )."""
        live = getattr( self, "_live_diagram", None )
        return ( live if live is not None else self.power_diagram() ).sphere_areas

    def power_diagram( self, weights = None ) -> PowerDiagram:
        """The `PowerDiagram` of the plan, at its weights ( or at `weights` ): to inspect or draw its cells.

        = Internals

        THE ON-DEMAND TOOL: the `PowerDiagram` for `weights` ( by default: the FITTED weights )
        -- always the SAME object, on which those weights are set. For drawing, for inspecting, for
        a functional that was not anticipated; nothing in the solve goes through it."""
        if weights is None and getattr( self, "_group_pd", None ) is not None:
            return self._group_pd                        # the groups' diagram ( `_split_groups` ): it draws their pieces
        self._pd.weights = self._weights_fit if weights is None else weights
        return self._pd

    # -- display ----------------------------------------------------------------------------------

    def add_to_viz( self, viz, weights = None, seeds = True, transport = False, target = True, **kwargs ):
        """Draws the plan into a `Visualizer`: the power diagram at the FITTED weights ( `weights`
        to see another one ), its seeds, and -- when `transport` -- the segment from each seed to
        the barycenter of its cell ( only with the fitted weights ). `target`: the target density
        adds what it knows of itself ( `Distribution.add_to_viz` ). `kwargs` are those of
        `PowerDiagram.add_to_viz`. For the quick ways to look at it -- `write_view`, `write_pvd`,
        `show` -- see `Displayable`."""
        self.power_diagram( weights ).add_to_viz( viz, seeds = seeds, **kwargs )
        if transport:
            if weights is not None:
                raise ValueError( "transport = True: the barycenters are those of the fitted weights" )
            d = self.problem.nb_dims
            # ( the cells are drawn around the given positions, as are the barycenters )
            pos = np.asarray( self._pd.positions ).reshape( -1, d )
            bar = np.asarray( self.barycenters ).reshape( -1, d )
            n = len( pos )
            viz.add_edges( np.concatenate( [ pos, bar ] ), np.stack( [ np.arange( n ), n + np.arange( n ) ], axis = 1 ),
                           color = "#d62728" )
        if target:
            self.problem.target.add_to_viz( viz )
        return viz

    # -- what the plan is WORTH -------------------------------------------------------------------

    def transport( self ):
        """`( cost, barycenters, masses )` at the FITTED weights: the cost `W_2^2 = sum_i int_{cell_i}
        |x - p_i|^2 rho` ( a scalar `Tensor` ), the barycenter of each cell ( `[ n, d ]` ) and
        its mass ( `[ n ]` ).

        All three are OUTPUTS of the call -- the solver measures them at the fitted weights, in the
        same C++ and with the same scratch. An empty cell keeps its seed as barycenter."""
        return self.cost, self.barycenters, self.cell_masses

    def cost_and_position_grad( self ):
        """`( cost, grad )`: `W_2^2` and its derivative with respect to the positions of the diracs, `2 m_i ( p_i - b_i )` ( `[ n, d ]` ).

        = Internals

        `( cost, grad )`: the cost, and its derivative with respect to the dirac POSITIONS
        ( `[ n, d ]` ) -- by the envelope theorem: at the optimal weights, the derivative of the cost
        with respect to `p_i` does not go through the cells, and equals `2 m_i ( p_i - b_i )`, `b_i` the
        barycenter of the cell and `m_i` its mass ( which is the target mass of the dirac ). It is the
        same formula as `SdotPlan1d`, and what a reconstruction consumes ( `otrec` )."""
        return self.cost, 2 * self.cell_masses * ( self._pd.positions - self.barycenters )
