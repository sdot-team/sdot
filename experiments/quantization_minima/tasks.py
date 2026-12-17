"""One task of `minima.py` each: a state relaxed, certified, and described"""
import numpy as np

from lattice import defects, descents, starts
from lattice.energy import HEXAGON, Energy

ITERATIONS = { "lloyd": 20000, "nesterov": 6000, "lbfgs": 6000 }


def relax( side, method, equal, seed ):
    x, box = starts.random( side, np.random.default_rng( seed ) )
    energy = Energy( box, equal )
    x, history = descend( energy, x, method, ITERATIONS[ method ], tol = 1e-9 )
    return certified( energy, x, history )


def grain( side, radius, degrees ):
    x, box = starts.rotated_grain( side, radius, degrees )
    energy = Energy( box, True )
    x1, history = descend( energy, x, "lbfgs", 6000, tol = 1e-9 )
    return dict( certified( energy, x1, history ), start = x )


def shake( kind, amplitude, side, seed ):
    """from the state where L-BFGS stops: `anneal`, 4000 Lloyd steps with a noise that falls linearly to 0; `kicks`, the
    diracs around a defect moved at random then relaxed, 250 times, kept when the energy is lower. `amplitude`: the standard
    deviation of the moves, in spacings; `repel`: see `repelled`"""
    rng = np.random.default_rng( 1000 + seed )
    x, box = starts.random( side, np.random.default_rng( seed ) )
    energy = Energy( box, True )
    x, _ = descend( energy, x, "lbfgs", 2000, tol = 1e-6 )
    before = dict( defects.summary( energy.diagram, len( x ) ), F = energy.evaluate( x )[ 0 ] / len( x ) / HEXAGON - 1 )
    x = { "anneal": annealed, "kicks": kicked, "repel": repelled }[ kind ]( energy, x, amplitude * starts.SPACING, rng )
    x, history = descend( energy, x, "lbfgs", 6000, tol = 1e-9 )
    return dict( certified( energy, x, history ), before = before )


def annealed( energy, x, amplitude, rng, steps = 4000 ):
    for k in range( steps ):
        g = energy.evaluate( x )[ 1 ]
        x = x - g / 2 + amplitude * ( 1 - k / steps ) * rng.normal( size = x.shape )
    return x


def kicked( energy, x, amplitude, rng, kicks = 250, reach = 3.0 ):
    F = energy.evaluate( x )[ 0 ]
    for _ in range( kicks ):
        energy.evaluate( x )
        bad = np.flatnonzero( defects.coordination( energy.diagram, len( x ) ) != 6 )
        if len( bad ) == 0:
            break
        away = x - x[ rng.choice( bad ) ]
        away -= energy.box * np.round( away / energy.box )
        near = np.linalg.norm( away, axis = 1 ) < reach * starts.SPACING
        y, _ = descend( energy, x + amplitude * near[ :, None ] * rng.normal( size = x.shape ), "lbfgs", 400, tol = 1e-4 )
        F1 = energy.evaluate( y )[ 0 ]
        if F1 < F:
            x, F = y, F1
    return x


def repelled( energy, x, amplitude, rng, stages = 60 ):
    """every dirac moved by `amplitude` away from its nearest neighbour, then relaxed, again and again: the best state met
    ( after Gonzalez, Choksi and Nave 2021, arXiv 2005.00094, whose move of reference is area / perimeter of a cell, 0.25 spacing )"""
    best, F = x, energy.evaluate( x )[ 0 ]
    for _ in range( stages ):
        energy.evaluate( x )
        d = energy.diagram
        order = np.lexsort( ( d.dist, d.i ) )
        nearest = order[ np.r_[ True, np.diff( d.i[ order ] ) > 0 ] ]
        x = x - amplitude * d.delta[ nearest ] / d.dist[ nearest, None ]
        x, _ = descend( energy, x, "lbfgs", 400, tol = 1e-4 )
        F1 = energy.evaluate( x )[ 0 ]
        if F1 < F:
            best, F = x, F1
    return best


def descend( energy, x, method, iterations, tol ):
    """until the root mean square of x - b is under `tol` ( in cell sizes ); the history at iterations evenly spread in log"""
    kept = set( np.unique( np.geomspace( 1, iterations, 60 ).astype( int ) ) - 1 )
    history = [ ]
    for it, ( x, F, g ) in zip( range( iterations ), descents.METHODS[ method ]( energy, x ) ):
        move = np.sqrt( np.mean( np.sum( g ** 2, 1 ) ) ) / 2
        if it in kept or move < tol:
            energy.evaluate( x )
            history.append( dict( it = it, excess = F / len( x ) / HEXAGON - 1, move = move, **defects.summary( energy.diagram, len( x ) ) ) )
        if move < tol:
            break
    return x, history


def certified( energy, x, history ):
    x, F, spectrum, saddles = descents.finish( energy, x )
    g = energy.evaluate( x )[ 1 ]
    d = energy.diagram
    return dict( n = len( x ), x = x, box = energy.box, history = history, excess = F / len( x ) / HEXAGON - 1, spectrum = spectrum, lowest = float( spectrum[ 0 ] ),
                 saddles = saddles, gradient = float( np.abs( g ).max() ), iterations = history[ -1 ][ "it" ], shortest = float( d.length.min() ),
                 sides = defects.coordination( d, len( x ) ), psi6 = defects.orientation( d, len( x ) ), **defects.summary( d, len( x ) ) )
