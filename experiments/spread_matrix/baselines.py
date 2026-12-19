"""What the new scheme is compared with"""

import time

import numpy

from sdot import Iterative, OtProblem, SumOfDiracs, Tuning

import rules
from newton import Result, solve


def sdot_today( problem, continuation = "auto", tol = 1e-3, max_iter = 2000 ):
    """the solver of the library on the same image: `( weights, stats )`"""
    settings = Iterative( tol = 0.0, max_iter = max_iter, on_failure = "ignore", continuation = continuation, tuning = Tuning( mass_rtol = tol ) )
    p = OtProblem( SumOfDiracs( problem.x ), problem.target.exact ).solve( settings )
    w = numpy.asarray( getattr( p.weights, "value", p.weights ) ).reshape( -1 ).astype( float )
    return w - w.mean(), p.stats


def continuation( problem, start = 0.25, ratio = 2 ** 0.5, smallest = 1e-3, floor = 1e-6, tol = 1e-3, stage_tol = 1e-1, max_iter = 300, **options ):
    """the usual ladder with the same Newton: BOTH densities blurred by `start, start / ratio, ...`, then the exact target"""
    w, history = None, [ ]
    sigma = start
    while sigma >= smallest:
        s = rules.quantized( sigma )
        r = solve( problem.blurred( s, floor ), rules.fixed( 0.0, floor ), w, tol = stage_tol, max_iter = max_iter, **options )
        for h in r.history: h.sigma = s
        w, history = r.weights, history + r.history
        sigma /= ratio
        if len( history ) > max_iter:
            return Result( w, False, history )
    r = solve( problem, rules.fixed( 0.0, floor ), w, tol = tol, max_iter = max_iter, **options )
    return Result( r.weights, r.converged, history + r.history )
