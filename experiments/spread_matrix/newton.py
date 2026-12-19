"""Newton on the dual of semi-discrete transport with TWO densities: the masses ( the right-hand side ) come from the exact
target, the matrix from a SPREAD one ( blurred, with a floor ), and the step is the optimal one along the direction.

Why it is safe: the dual `Phi( w )` is concave and `grad Phi = nu - a( w )` whatever the matrix. A spread density with a floor is
positive everywhere, so its matrix `M` is a connected laplacian and `d = M^-1 ( nu - a )` is an ascent direction. `Phi` along `d`
has a monotone slope: the optimal step is its zero, and no cell has to keep a mass."""

from dataclasses import dataclass, field

import numpy

import stabilizers
from laplacian import Laplacian
from line_search import optimal_step
from residual import Residual
from targets import image, masses_of


@dataclass
class Iterate:
    """what the spread rule sees, and what is kept of each iteration"""
    sigma      : float
    floor      : float
    step       : float
    nb_masses  : int       # diagrams asked by the line search
    err_max    : float     # max | a - nu | / nu, before the step
    err_l1     : float     # the share of the mass that is in the wrong cell, before the step
    walk_max   : float     # how far the walls of the cells moved: the farthest...
    walk_rms   : float     # ... and the mean ( the walls weighted by their coefficient in M )
    nb_revived : int
    want_rms   : float = 0.0   # the mean again, had the step been a whole one: what the direction asked for


@dataclass
class Result:
    weights   : numpy.ndarray
    converged : bool
    history   : list = field( default_factory = list )

    @property
    def nb_iter( self ): return len( self.history )
    @property
    def nb_masses( self ): return sum( h.nb_masses for h in self.history )


def mass_errors( a, nu ):
    return float( numpy.abs( a - nu ).max() / nu.min() ), float( 0.5 * numpy.abs( a - nu ).sum() )


def slope_along( target, nu, x, w, d, density, keep ):
    """the slope of the dual at `w + t d`; `None` when a cell holds less than `keep` of its mass at `t = 0` in the SPREAD density
    `density` ( it is about to lose its geometry, and its row of the next matrix )"""
    low = keep * numpy.minimum( masses_of( density, x, w ), nu )
    def slope( t ):
        if keep > 0 and ( masses_of( density, x, w + t * d ) < low ).any():
            return None
        return float( ( nu - target.masses( x, w + t * d ) ) @ d )
    return slope


def solve( problem, rule, w = None, tol = 1e-3, max_iter = 200, search_tol = 1e-2, stabilizer = stabilizers.crushed(), residual = "lin", keep = 0.0, lift = True, verbose = False ):
    """`rule( history, w )` gives the `( sigma, floor )` of the next matrix. The cells that lose their geometry:
      - `stabilizer`: what is added to the matrix, where the density says nothing ( `stabilizers.py` );
      - `residual`: the right-hand side ( `residual.py` ), the plain gap again if it does not climb the dual;
      - `lift`: their weights are first raised until they touch the support ( an ascent of the dual, with no diagram );
      - `keep`: the steps that make them disappear are refused ( `slope_along`; 0: the steps are free )"""
    x, nu, target = problem.x, problem.nu, problem.target
    w = numpy.zeros( len( x ) ) if w is None else w.copy()
    res = Result( w, False )
    constant = image( numpy.ones( ( 2, 2 ) ) )
    voronoi = Laplacian( x, 0 * w, constant )
    right = Residual( residual )
    for _ in range( max_iter ):
        a = target.masses( x, w )
        err_max, err_l1 = mass_errors( a, nu )
        if err_max <= tol:
            res.converged = True
            break
        sigma, floor = rule( res.history, w )
        density = target.spread( sigma, floor )
        M = Laplacian( x, w, density )
        nb_revived = 0
        if lift and M.empty.any():                            # ( a cell with no geometry has no row in M )
            w = target.revive( x, w, M.empty )
            nb_revived = int( M.empty.sum() )
            M, a = Laplacian( x, w, density ), target.masses( x, w )
        fill = masses_of( density, x, w ) / nu
        extra = stabilizer( voronoi, fill, err_l1, lambda: Laplacian( x, w, constant ) )
        d = M.solve( right.rhs( a, nu, fill ), extra )
        if ( nu - a ) @ d <= 0:
            d = M.solve( nu - a, extra )
        if verbose:
            print( f"{ len( res.history ) :3d} sigma { sigma :.4f}  max { err_max :.2e} l1 { err_l1 :.3f}  diag { M.diag.min() :.1e} { numpy.median( M.diag ) :.1e}  max | d | { numpy.abs( d ).max() :.1e}  revived { nb_revived }", flush = True )
        step, nb_masses = optimal_step( slope_along( target, nu, x, w, d, density, keep ), float( ( nu - a ) @ d ), search_tol )
        walk_max, walk_rms = M.wall_walk( step * d )
        w = w + step * d
        w -= w.mean()
        res.history.append( Iterate( sigma, floor, step, nb_masses, err_max, err_l1, walk_max, walk_rms, nb_revived, M.wall_walk( d )[ 1 ] ) )
        if step == 0:
            break
    res.weights = w
    return res
