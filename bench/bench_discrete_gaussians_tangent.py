"""THE TANGENT OF THE WEIGHTS IN THE WIDTH, for the direct discrete-discrete solve ( `bench_discrete_gaussians.py` ).

The widths go down by `sqrt( 2 )` each stage: `s_k = h 2^(-k/2)`. Each stage is a solve started from a PREDICTION of its
weights from the stages before ( `continuation = "never"` ), and the question is how many Newton iterations / diagrams
the prediction saves, and how far down the chain stays converged:

  `warm`       the previous weights
  `secant_s`   linear in `s` through the two previous stages            ( no new solve )
  `secant_v`   linear in `v = s^2` ( the variance, how a gaussian depends on its width )
  `secant_l`   linear in `log s`
  `tangent_s`  the previous weights plus `dw/ds` times the step, `dw/ds` by a forward difference of the SAME problem at `s ( 1 + e )`
               warm-started ( `e = 1e-3`; the Jacobian `dm/dw` is well conditioned there, so this is the implicit derivative
               `- H^-1 dm/ds` up to `O( e )` ), its cost counted apart
  `tangent_v`  the same, followed in `v`

A stage that does not converge is solved again from nothing ( the solver's own continuation ) and counted as a `fallback`.

    errand run -o --env lmo-torch --cpus 16 --ram 16G sdot-ffi/bench/bench_discrete_gaussians_tangent.py --ns=1000
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

if "cpu" in os.environ.get( "TANGENT_DEVICE", "cpu" ):
    os.environ.setdefault( "LOOM_DEVICE", "cpu" )

import numpy
from scipy.spatial import cKDTree

sys.path.insert( 0, str( Path( __file__ ).parent ) )
from bench_discrete_continuation import candidates, clouds, exact_from
from bench_discrete_gaussians import solve


def predict( mode, hist, s_new ):
    """the weights predicted at `s_new` from `hist`: [ ( s, w, dwds ) ] of the stages done"""
    s, w, dw = hist[ -1 ]
    if mode == "warm":
        return w
    if mode.startswith( "secant" ):
        if len( hist ) < 2:
            return w
        ( sa, wa, _ ), ( sb, wb, _ ) = hist[ -2 ], hist[ -1 ]
        f = { "secant_s": lambda t: t, "secant_v": lambda t: t * t, "secant_l": numpy.log }[ mode ]
        return wb + ( wb - wa ) * ( f( s_new ) - f( sb ) ) / ( f( sb ) - f( sa ) )
    if dw is None:
        return w
    return w + dw * ( s_new - s ) if mode == "tangent_s" else w + dw / ( 2 * s ) * ( s_new ** 2 - s ** 2 )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument( "--ns", default = "1000" )
    ap.add_argument( "--kinds", default = "uniform,clusters" )
    ap.add_argument( "--stages", type = int, default = 12, help = "widths h 2^(-k/2), k = 0 .. stages" )
    ap.add_argument( "--modes", default = "warm,secant_s,secant_v,secant_l,tangent_s,tangent_v" )
    ap.add_argument( "--eps", type = float, default = 1e-3 )
    a = ap.parse_args()
    out = os.environ.get( "ERRAND_OUT_DIR" ) or sys.exit( "run with errand -o" )
    rows = [ ]

    x, y = clouds( "uniform", 500, numpy.random.default_rng( 1 ) )
    solve( x, y, 0.02 )                                         # compilations, out of the timings

    for kind in a.kinds.split( "," ):
        for n in ( int( float( v ) ) for v in a.ns.split( "," ) ):
            x, y = clouds( kind, n, numpy.random.default_rng( 0 ) )
            h = n ** -0.5
            w, _, _, _ = solve( x, y, h )
            _, rounds, _, T = exact_from( x, y, candidates( x, y, w, 32 ) )
            assert rounds > 0
            tree = cKDTree( y )
            exact = tree.query( T )[ 1 ]
            for mode in a.modes.split( "," ):
                hist, total = [ ], 0.0
                for k in range( a.stages + 1 ):
                    s = h * 2.0 ** ( -k / 2 )
                    fallback, extra_diag, t0 = False, 0, time.perf_counter()
                    if not hist:
                        w, bar, st, _ = solve( x, y, s )                 # the first stage: the solver's own continuation
                    else:
                        w, bar, st, _ = solve( x, y, s, predict( mode, hist, s ), "never" )
                        if str( st[ "status" ] ) != "converged":
                            fallback = True
                            w, bar, st, _ = solve( x, y, s )
                    dw = None
                    if mode.startswith( "tangent" ) and str( st[ "status" ] ) == "converged":
                        w2, _, st2, _ = solve( x, y, s * ( 1 + a.eps ), w, "never" )
                        if str( st2[ "status" ] ) == "converged":
                            dw = ( w2 - w ) / ( a.eps * s )
                        extra_diag = int( st2[ "nb_diag" ] )
                    t = time.perf_counter() - t0
                    total += t
                    ok = str( st[ "status" ] ) == "converged"
                    rows.append( dict( kind = kind, n = n, mode = mode, k = k, c = s / h, t = t, status = str( st[ "status" ] ), fallback = fallback,
                                       nb_iter = int( st[ "nb_iter" ] ), nb_diag = int( st[ "nb_diag" ] ), tangent_diag = extra_diag,
                                       hit = float( ( tree.query( bar )[ 1 ] == exact ).mean() ),
                                       map = float( numpy.sqrt( ( ( bar - y[ exact ] ) ** 2 ).sum( 1 ).mean() ) / h ) ) )
                    print( "  ".join( f"{ q }={ v :.4g}" if isinstance( v, float ) else f"{ q }={ v }" for q, v in rows[ -1 ].items() ), flush = True )
                    ( Path( out ) / "rows.json" ).write_text( json.dumps( rows, indent = 1 ) )
                    if not ok:
                        break
                    hist.append( ( s, w, dw ) )
