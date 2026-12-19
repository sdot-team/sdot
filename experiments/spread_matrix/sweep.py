"""Several schemes on one case, a line each: `sweep.py CASE N SEEDS MAX_ITER [ "rule ; options" ... ]` ( none: `SCHEMES` )

A scheme is `rule ; options` ( python, see `rules.py` and `newton.solve` ), `continuation ; options`, or `sdot`."""
import json, os, sys, time
from dataclasses import asdict
from pathlib import Path

import numpy

import rules
import stabilizers
from baselines import continuation, sdot_today
from cases import case
from newton import solve
from targets import power_nearest


NEW = "stabilizer = crushed( 1 )"                        # what keeps a row to the crushed cells ( `stabilizers.py` )
SCHEMES = {                                             # name -> scheme: the campaign of the report
    "sdot"          : "sdot",
    "ladder"        : "continuation ; lift = False, stabilizer = none(), keep = 0.1",
    "width 0"       : f"fixed( 0, 1e-2 ) ; { NEW }",
    "width rms"     : f"travelled( 1, 0.5, 1e-2, norm = 'walk_rms' ) ; { NEW }",
    "width max"     : f"travelled( 0.5, 0.5, 1e-2 ) ; { NEW }",
    "width 0.02"    : f"fixed( 0.02, 1e-2 ) ; { NEW }",
    "width known"   : f"known( 0.2, 1e-2, quantile = 0.9 ) ; { NEW }",
    "no lift"       : f"fixed( 0, 1e-2 ) ; lift = False, { NEW }",
    "no anchor"     : "fixed( 0, 1e-2 ) ; stabilizer = none()",
    "rough step"    : f"fixed( 0, 1e-2 ) ; search_tol = 0.5, { NEW }",
}


def misplaced( pb, w ):
    """diracs only: the share of the points that the weights `w` do not send where the exact assignment ( a network simplex ) does"""
    if not pb.name.startswith( "diracs" ):
        return None
    import ot
    y = pb.target.y
    plan = ot.emd( pb.nu, numpy.full( len( y ), 1 / len( y ) ), ( ( pb.x[ :, None, : ] - y[ None, :, : ] ) ** 2 ).sum( 2 ), numItermax = 10_000_000 )
    return float( ( plan.argmax( 0 ) != power_nearest( pb.x, w, y )[ 1 ] ).mean() )


def reference( pb ):
    """weights of the solution, for `rules.oracle`: the exact assignment for diracs, the plain scheme otherwise"""
    if pb.name.startswith( "diracs" ):
        import ot
        C = ( ( pb.x[ :, None, : ] - pb.target.y[ None, :, : ] ) ** 2 ).sum( 2 )
        _, log = ot.emd( pb.nu, numpy.full( len( pb.target.y ), 1 / len( pb.target.y ) ), C, log = True, numItermax = 10_000_000 )
        return numpy.asarray( log[ "u" ] )
    return solve( pb, rules.fixed( 0.0, 1e-2 ), max_iter = 300 ).weights


def run( pb, scheme, max_iter ):
    """a row: what the scheme cost, and its history"""
    rule, _, options = ( s.strip() for s in scheme.partition( ";" ) )
    options = eval( f"dict( { options } )", vars( stabilizers ) )
    t = time.time()
    if rule == "sdot":
        w, st = sdot_today( pb, max_iter = max_iter, **options )
        return dict( scheme = scheme, converged = str( st[ "status" ] ).startswith( "converged" ), iters = int( st[ "nb_iter" ] ), masses = int( st[ "nb_diag" ] ), t = time.time() - t, status = str( st[ "status" ] ) )
    r = continuation( pb, max_iter = max_iter, **options ) if rule == "continuation" else solve( pb, eval( rule, { **vars( rules ), 'known': lambda *a, **k: rules.oracle( pb.x, reference( pb ), *a, **k ) } ), max_iter = max_iter, **options )
    return dict( scheme = scheme, converged = r.converged, iters = r.nb_iter, masses = r.nb_masses, t = time.time() - t, misplaced = misplaced( pb, r.weights ), status = "" if r.converged else f"l1 { r.history[ -1 ].err_l1 :.1e}", history = [ asdict( h ) for h in r.history ] )


if __name__ == "__main__":
    name, n, max_iter = sys.argv[ 1 ], int( sys.argv[ 2 ] ), int( sys.argv[ 4 ] )
    seeds = range( *map( int, sys.argv[ 3 ].split( ":" ) ) )     # `3`: the draws 0, 1, 2; `10:15`: 10 to 14
    schemes = { s: s for s in sys.argv[ 5: ] } or SCHEMES
    out = Path( os.environ.get( "ERRAND_OUT_DIR" ) or sys.exit( "run with errand run -o" ) )
    rows = [ ]
    for seed in seeds:
        pb = case( name, n, seed )
        for label, scheme in schemes.items():
            if scheme.startswith( "sdot" ) and name.startswith( "diracs" ):
                continue                                 # ( the library has no target made of diracs )
            try:
                row = run( pb, scheme, max_iter )
            except Exception as e:                       # ( a scheme that breaks is a result )
                row = dict( scheme = scheme, converged = False, iters = -1, masses = -1, t = 0.0, status = f"{ type( e ).__name__ }: { str( e )[ :80 ] }" )
            rows.append( dict( case = name, n = n, seed = seed, label = label, **row ) )
            ( out / "rows.json" ).write_text( json.dumps( rows ) )
            print( f"ROW { name } { n } #{ seed } { 'ok ' if row[ 'converged' ] else 'NON' } { row[ 'iters' ] :4d} mat { row[ 'masses' ] :5d} masses { row[ 't' ] :6.1f} s | { label } | { row[ 'status' ] } { row.get( 'misplaced' ) if row.get( 'misplaced' ) is not None else '' }", flush = True )
