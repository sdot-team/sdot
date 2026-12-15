"""PURE DISCRETE-DISCRETE solved by sdot DIRECTLY: n diracs x, and as density a sum of n isotropic gaussians of width
`s = c h` ( h = n^-1/2 ) on the targets y. Each cell holds the mass of one target: as `s -> 0`, cell i holds one gaussian
and its barycenter is the point dirac i is sent to.

    errand run -o --env lmo-torch --gpus 1 --cpus 8 --ram 24G sdot-ffi/bench/bench_discrete_gaussians.py --ns=1000,10000

Three ways down to a small `s`:
  `cold`    one solve per width, from nothing ( the solver's own width continuation )
  `warm`    a chain of widths, each solve started from the previous weights
  `secant`  the same, started from the weights extrapolated linearly in `s` from the two previous widths
Against the exact assignment ( POT's network simplex, `bench_discrete_continuation.exact_from` ):
  `map`     rms | barycenter_i - y_exact( i ) | / h
  `hit`     share of the diracs whose barycenter is nearest to their exact target
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy
from scipy.spatial import cKDTree

from sdot import Iterative, OtProblem, SumOfDiracs, SumOfGaussians

sys.path.insert( 0, str( Path( __file__ ).parent ) )
from bench_discrete_continuation import candidates, clouds, exact_from, host


def solve( x, y, s, weights0 = None, continuation = "auto" ):
    t = time.perf_counter()
    settings = Iterative( weights0 = weights0, continuation = continuation, on_failure = "ignore", max_iter = 200 )
    density = SumOfGaussians( y, numpy.full( len( y ), s ), support_sigmas = None, support_box = ( [ 0.0, 0.0 ], [ 1.0, 1.0 ] ) )
    p = OtProblem( SumOfDiracs( x ), density ).solve( settings )
    w, bar = host( p.weights ).reshape( -1 ), host( p.barycenters )
    return w, bar, p.stats, time.perf_counter() - t


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument( "--ns", default = "1000,10000" )
    ap.add_argument( "--kinds", default = "uniform,clusters" )
    ap.add_argument( "--widths", default = "1,0.5,0.25,0.125,0.0625,0.03125", help = "c in s = c h, decreasing" )
    ap.add_argument( "--modes", default = "cold,warm,secant" )
    a = ap.parse_args()
    out = os.environ.get( "ERRAND_OUT_DIR" ) or sys.exit( "run with errand -o" )
    widths = [ float( v ) for v in a.widths.split( "," ) ]
    rows = [ ]

    x, y = clouds( "uniform", 500, numpy.random.default_rng( 1 ) )
    solve( x, y, 0.02 )                                         # compilations, out of the timings

    for kind in a.kinds.split( "," ):
        for n in ( int( float( v ) ) for v in a.ns.split( "," ) ):
            x, y = clouds( kind, n, numpy.random.default_rng( 0 ) )
            h = n ** -0.5
            # the exact assignment, from the candidates of nearest neighbours of a cheap solve
            w, _, _, _ = solve( x, y, h )
            cost, rounds, _, T = exact_from( x, y, candidates( x, y, w, 32 ) )
            assert rounds > 0
            exact = cKDTree( y ).query( T )[ 1 ]
            for mode in a.modes.split( "," ):
                done, total = [ ], 0.0                          # done: [ ( s, w ) ] of the chain
                for c in widths:
                    s, w0 = c * h, None
                    if mode != "cold" and done:
                        w0 = done[ -1 ][ 1 ]
                        if mode == "secant" and len( done ) > 1:
                            ( sa, wa ), ( sb, wb ) = done[ -2 ], done[ -1 ]
                            w0 = wb + ( wb - wa ) * ( s - sb ) / ( sb - sa )
                    w, bar, st, t = solve( x, y, s, w0, "auto" if w0 is None else "never" )
                    total += t
                    ok = str( st[ "status" ] )
                    rows.append( dict( kind = kind, n = n, mode = mode, c = c, t = t, t_chain = total if mode != "cold" else t,
                                       status = ok, nb_iter = int( st.get( "nb_iter", -1 ) ), nb_diag = int( st.get( "nb_diag", -1 ) ), t_diag = float( st.get( "t_diag", -1 ) ), stages = int( st.get( "nb_continuation_steps", 0 ) ),
                                       map = float( numpy.sqrt( ( ( bar - y[ exact ] ) ** 2 ).sum( 1 ).mean() ) / h ),
                                       hit = float( ( cKDTree( y ).query( bar )[ 1 ] == exact ).mean() ) ) )
                    print( "  ".join( f"{ k }={ v :.4g}" if isinstance( v, float ) else f"{ k }={ v }" for k, v in rows[ -1 ].items() ), flush = True )
                    ( Path( out ) / "rows.json" ).write_text( json.dumps( rows, indent = 1 ) )
                    if ok.lower() not in ( "converged", "ok", "0" ):
                        break                                   # ( narrower widths will not do better )
                    done.append( ( s, w ) )
