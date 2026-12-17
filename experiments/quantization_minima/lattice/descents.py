"""Descents on an `Energy`. Each first order method is a generator of `( x, F, gradient )`, one per iteration; `finish` is
the Newton method that brings a state to a critical point to rounding, through the saddles, and returns its spectrum."""
import numpy as np


def lloyd( energy, x ):
    while True:
        F, g = energy.evaluate( x )
        yield x, F, g
        x = x - g / 2


def nesterov( energy, x ):
    """step 1 / L ( that of Lloyd ), the momentum forgotten when it goes uphill"""
    y, t = x, 1.0
    while True:
        F, g = energy.evaluate( y )
        yield y, F, g
        new = y - g / 2
        if np.sum( g * ( new - x ) ) > 0:
            y, t = new, 1.0
        else:
            s = ( 1 + np.sqrt( 1 + 4 * t * t ) ) / 2
            y, t = new + ( t - 1 ) / s * ( new - x ), s
        x = new


def lbfgs( energy, x, memory = 20, max_move = 0.3 ):
    F, g = energy.evaluate( x )
    S, Y = [ ], [ ]
    while True:
        yield x, F, g
        step = -_two_loops( g, S, Y )
        if np.sum( step * g ) >= 0:
            S, Y, step = [ ], [ ], -g / 2
        step *= min( 1, max_move / np.linalg.norm( step, axis = 1 ).max() )
        t = 1.0
        while True:
            x1 = x + t * step
            F1, g1 = energy.evaluate( x1 )
            # ( near the end F is constant to rounding: the gradient decides )
            if F1 <= F + 1e-4 * t * np.sum( step * g ) or ( F1 <= F + 1e-12 * F and np.linalg.norm( g1 ) < np.linalg.norm( g ) ) or t < 1e-4:
                break
            t /= 2
        if np.sum( ( x1 - x ) * ( g1 - g ) ) > 1e-14 * np.sum( ( g1 - g ) ** 2 ):
            S, Y = ( S + [ x1 - x ] )[ -memory: ], ( Y + [ g1 - g ] )[ -memory: ]
        x, F, g = x1, F1, g1


def _two_loops( g, S, Y ):
    q, alphas = g.copy(), [ ]
    for s, y in zip( S[ ::-1 ], Y[ ::-1 ] ):
        alphas.append( np.sum( s * q ) / np.sum( s * y ) )
        q -= alphas[ -1 ] * y
    q *= np.sum( S[ -1 ] * Y[ -1 ] ) / np.sum( Y[ -1 ] ** 2 ) if S else 0.5
    for s, y, a in zip( S, Y, alphas[ ::-1 ] ):
        q += ( a - np.sum( y * q ) / np.sum( s * y ) ) * s
    return q


METHODS = { "lloyd": lloyd, "nesterov": nesterov, "lbfgs": lbfgs }


def finish( energy, x, tol = 1e-11, max_iter = 100 ):
    """saddle-free Newton ( |eigenvalues| ), kicked off the saddles along their lowest mode, until the gradient is under
    `tol` and no eigenvalue is negative. Returns x, F, the eigenvalues of the Hessian over 2 ( the 2 translations taken out )
    and the number of saddles met"""
    F, g = energy.evaluate( x )
    n, saddles = len( x ), 0
    for _ in range( max_iter ):
        lam, V = np.linalg.eigh( energy.hessian() / 2 )
        translations = np.sum( V[ 0::2 ].sum( 0, keepdims = True ) ** 2 + V[ 1::2 ].sum( 0, keepdims = True ) ** 2, 0 ) / n
        zero = np.zeros( 2 * n, bool )
        zero[ np.argsort( -translations )[ :2 ] ] = True
        small = np.abs( g ).max() < tol
        if small and lam[ ~zero ].min() > 0:
            return x, F, np.sort( lam[ ~zero ] ), saddles
        if small:                                              # a saddle: down its lowest mode
            saddles += 1
            step = 0.05 * V[ :, np.argmin( np.where( zero, np.inf, lam ) ) ].reshape( n, 2 ) * np.sqrt( n ) / 4
        else:
            coefs = V.T @ ( g.ravel() / 2 )
            coefs[ zero ] = 0
            step = -( V @ ( coefs / np.maximum( np.abs( lam ), 1e-9 ) ) ).reshape( n, 2 )
        step *= min( 1, 0.2 / np.linalg.norm( step, axis = 1 ).max() )
        t = 1.0
        while True:
            F1, g1 = energy.evaluate( x + t * step )
            if F1 < F or np.linalg.norm( g1 ) < np.linalg.norm( g ) or t < 1e-6:
                break
            t /= 2
        x, F, g = x + t * step, F1, g1
    return x, F, np.sort( lam[ ~zero ] ), -1                   # not converged
