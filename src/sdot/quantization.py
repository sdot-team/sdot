"""`quantization` : OPTIMAL QUANTIZATION of a density by Lloyd's algorithm, in its transport form.

    pos = sdot.quantization( target, pos0 )
    pos = sdot.quantization( target, 1000 )         # 1000 diracs, starting uniformly at random in the support
    pos = sdot.quantization( target, 100000, start = "lebesgue" )      # another starting strategy

The diracs keep their masses ( equal by default ) and only MOVE : at each iteration, the
transport from the diracs to `target` is solved, and each dirac goes to the barycenter of its
cell. It is the fixed point of `W_2( diracs, target )` with respect to the positions -- the step
`x <- b( x )` is exactly a gradient step of size `1 / ( 2 m_i )` on `W_2^2`, which therefore
decreases at each iteration. With equal masses, the result is a blue noise distributed like
`target` ( de Goes et al., "Blue noise through optimal transport", 2012 ).

= The starting positions

Given a NUMBER of diracs, `start` says where they start:

* `"random"` ( the default ): uniformly at random in the support of `target`;
* `"lebesgue"`: a rough quantization of the UNIFORM density on that support ( `lebesgue_start`: 3 Lloyd steps from random
  points ). Random points have pairs as close as one likes, the closer the more there are; these have none, and no lattice
  order either. It pays for large `n` on contrasted targets ( 4e4 diracs on flat areas with sharp edges: the first transport
  took 26 Newton steps instead of 132 ), not for a few thousand diracs;
* a function `( target, n, seed ) -> [ n, d ]`.

= The stopping criterion

Lloyd converges LINEARLY, and slowly : the moves never become exactly zero, they get smaller
than what matters. What matters is the size of a cell, and `sqrt( W_2^2 )` is precisely the
typical distance between a point of the target and its dirac -- so the criterion is

    rms_i | b_i - x_i |  <=  tol * sqrt( W_2^2 )

scale free, independent of `n` and of the dimension. `tol = 2e-2` ( the default ) : the moves are
a fiftieth of a cell, the eye no longer sees them. Lower values cost many more iterations
( the rate depends on the conditioning of the target ), for a point set that does not look different.

= The cost of an iteration

The problem is KEPT from one iteration to the next ( `OtProblem` ) : the weights of the previous
solution are the starting point of the next one, and since the diracs moved a little, a few Newton steps
suffice -- the cost of an iteration is the cost of these few steps, not that of a fresh solve.

The transports need not be precise either : a mass error of `1e-4` times the mass of a dirac moves its
barycenter by far less than the moves Lloyd still makes. Hence the default tolerance of the solver,
`1e-4 / n` ( relative to the mass of a dirac, where `Iterative`'s default is absolute ), and a solve
that STAGNATES above it does not stop the iterations : its solution is used, with a warning.
"""

import numbers
import warnings

import loom
import numpy
from loom.boundary import _to_framework, universe_of
from loom.tensor.host import to_host

from .OtProblem import Direct, Iterative, OtNotConverged, OtProblem
from .distributions.SumOfDiracs import SumOfDiracs


def quantization( target, positions, masses = None, *, start = "random", periodicity = None, radial_func = None, target_mass = 1.0, tol = 2e-2,
                  max_iter = 200, callback = None, verbose = False, ot_tol = None, seed = None, **settings ):
    """Positions of diracs that quantize `target` optimally, by Lloyd iterations: each dirac moves to the barycenter of its
    cell until the moves are small. Returns the positions, `[ n, d ]`.

    * `positions`: the starting positions `[ n, d ]`, or a number of diracs, then placed by `start`.
    * `start`: for a number of diracs, `"random"` ( uniformly in the support of `target`, with `seed` ), `"lebesgue"` ( a rough
      quantization of the uniform density on the support: no close pairs, worth it for large numbers ) or a function
      `( target, n, seed ) -> [ n, d ]`.
    * `masses`: the mass of each dirac `[ n ]`, equal by default.
    * `periodicity`, `radial_func`: those of the transport ( see `OtProblem` ) -- Lloyd on a torus, a Klein bottle...; the
      positions then stay next to where they started, possibly outside the support.
    * `target_mass`: the share of `target` the diracs take ( a partial transport, see `SumOfDiracs` ), `1` by default.
    * `tol`: stop when the root mean square move is under `tol` times the size of the cells. `max_iter`: at most.
    * `callback( iteration, positions, plan )`: called after each solve -- to record the iterations.
    * `ot_tol` and the other keywords: the settings of the solver ( see `Iterative` ).

    = Internals

    The positions of diracs that QUANTIZE `target` optimally, by Lloyd iterations starting from
    `positions` ( `[ n, d ]` ). Returns the final positions, `[ n, d ]`, in the caller's framework.

    `positions` can also be a NUMBER of diracs, placed by `start`: by default uniformly at random in the
    support of `target` ( its `bounding_half_spaces` ), drawn with `numpy.random.default_rng( seed )`.

    `masses` : `[ n ]`, the mass of each dirac ( kept during the iterations ) -- equal by default. `periodicity`, `radial_func`:
    given to `OtProblem`; `target_mass`: to each `SumOfDiracs`.
    `tol` : the relative stopping criterion ( see the module ) -- the root mean square move must be
    lower than `tol` times the square root of the transport cost. `max_iter` : the number of
    iterations at most ( a warning is issued if it is reached first ). `callback( iteration, positions, plan )`
    is called after each solve, with the positions FOR WHICH `plan` was solved ( `iteration = 0`:
    the starting positions ) -- the way to record the trajectory. `settings` : those of the solver
    of the regime ( `Iterative` for `d >= 2`, see `ot_solve` ) -- `tol` excepted, which is named
    `ot_tol` here ( `1e-4 / n` by default, see the module ).
    """
    if not ( callable( start ) or start in ( "random", "lebesgue" ) ):
        raise ValueError( f"sdot.quantization: `start` is 'random', 'lebesgue' or a function `( target, n, seed )` ( got { start !r} )" )
    if isinstance( positions, numbers.Integral ):
        n = int( positions )
        if callable( start ):
            drawn = start( target, n, seed )
        else:
            drawn = lebesgue_start( target, n, seed ) if start == "lebesgue" else uniform_in_support( target, n, seed )
        if isinstance( drawn, numpy.ndarray ):
            drawn = _to_framework( drawn, universe_of( ( target, masses ) ) )
        positions = drawn
    elif start != "random":
        raise ValueError( "sdot.quantization: `start` places a NUMBER of diracs, the positions are given here" )

    pb = OtProblem( SumOfDiracs( positions, masses, target_mass = target_mass ), target, periodicity = periodicity, radial_func = radial_func )
    nb_diracs = pb.source.nb_diracs.value
    if pb.regime == "direct":
        solver_settings = Direct( with_barycenters = True, **settings )
    else:
        solver_settings = Iterative( tol = 1e-4 / nb_diracs if ot_tol is None else ot_tol, **settings )

    # RAW arrays ( of the caller's framework, on its device ): the barycenters' axes belong to the plan,
    # the positions' to the cloud -- two loom tensors with different axes would broadcast to an outer product
    x = pb.source.positions.value
    stagnations = []
    for iteration in range( max_iter + 1 ):
        try:
            plan = pb.solve( solver_settings, verbose )
        except OtNotConverged as e:
            if e.solution.stats[ "status" ] != "stagnation":
                raise
            plan = e.solution
            stagnations.append( plan.stats[ "residual" ] )
        if callback is not None:
            callback( iteration, pb.source.positions, plan )

        b = plan.barycenters.value
        # on the host: the positions given may be NumPy while the barycenters are a tensor of the card
        ratio = ( float( ( ( numpy.asarray( to_host( b ) ) - numpy.asarray( to_host( x ) ) ) ** 2 ).sum() ) / nb_diracs / float( plan.cost ) ) ** 0.5
        if ratio <= tol or iteration == max_iter:
            break

        pb.source = SumOfDiracs( b, masses, target_mass = target_mass )
        x = b

    if stagnations:
        warnings.warn( f"sdot.quantization: { len( stagnations ) } of { iteration + 1 } transports stagnated above their tolerance "
                       f"( worst residual { max( stagnations ) :.3g}, for a dirac mass of { 1 / nb_diracs :.3g} ) -- their "
                       "solutions were used all the same", stacklevel = 3 )
    if ratio > tol:
        warnings.warn( f"sdot.quantization: { max_iter } iterations without reaching tol = { tol } ( the last "
                       f"move is { ratio :.3g} times the cell size )", stacklevel = 3 )
    return plan.barycenters


def lebesgue_start( target, n, seed = None, iterations = 3 ):
    """`n` points ( a host `[ n, d ]` array ) spread evenly over the support of `target`: `iterations` Lloyd steps on the
    uniform density of its `bounding_half_spaces`, from uniform random points. It only depends on the support, `n` and `seed`."""
    from .distributions.Polytope import Polytope

    support = None if hasattr( target, "random_points" ) else target.bounding_half_spaces()
    if support is None:
        raise ValueError( "sdot.quantization: `start = 'lebesgue'` needs a target with a support ( `bounding_half_spaces` )" )
    domain = Polytope( *( numpy.asarray( to_host( a ), dtype = float ) for a in support ) )
    with warnings.catch_warnings():                                      # ( rough on purpose: `tol` is not reached )
        warnings.simplefilter( "ignore" )
        res = quantization( domain, uniform_in_support( domain, n, seed ), max_iter = iterations - 1, ot_tol = 0.1 / n )
    return numpy.asarray( to_host( getattr( res, "value", res ) ), dtype = float )


def uniform_in_support( target, n, seed = None ):
    """`n` points drawn uniformly at random in the support of `target` ( a host `[ n, d ]` array ): in the
    polytope of its `bounding_half_spaces`, by rejection in the bounding box of its vertices -- or by its own
    `random_points( n, seed )` when it has one ( a density carried by lines or surfaces: the points on them )."""
    from .drawing.polytope import vertices_of

    if hasattr( target, "random_points" ):
        return numpy.asarray( target.random_points( n, seed ), dtype = float )

    support = target.bounding_half_spaces()
    if support is None:
        raise ValueError( "sdot.quantization: the target declares no support ( `bounding_half_spaces` is None ), "
                          "the starting positions have to be given" )
    dirs, offs = ( numpy.asarray( a, dtype = float ) for a in support )
    offs = offs.reshape( -1 )
    verts, _ = vertices_of( dirs, offs )
    lo, hi = verts.min( axis = 0 ), verts.max( axis = 0 )

    rng = numpy.random.default_rng( seed )
    res = numpy.zeros( ( 0, len( lo ) ) )
    while len( res ) < n:
        x = rng.uniform( lo, hi, ( 2 * ( n - len( res ) ) + 16, len( lo ) ) )
        res = numpy.concatenate( [ res, x[ numpy.all( x @ dirs.T <= offs, axis = 1 ) ] ] )
    return res[ :n ]
