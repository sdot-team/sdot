"""The scheme in the library ( `Tuning( spread_matrix = True )`, C++ ) against the library as it is: `library.py CASE N SEEDS [ walls,cells,sdot ] [ MAX_ITER ] [ 'forget=0.8 floor=0.01' ]`

A line and a row of `rows.json` per solve, with the history of the residual."""
import json, os, sys, time
from pathlib import Path

import numpy

from sdot import Iterative, OtProblem, SumOfDiracs, Tuning

from cases import case

TOL = 1e-3                                               # max | a - nu | / nu


def solve( pb, spread, max_iter ):
    """a row: what the solve cost, and whether its masses are right ( computed here from what it returns )"""
    settings = Iterative( tol = 0.0, max_iter = max_iter, on_failure = "ignore", tuning = Tuning( mass_rtol = TOL, spread_matrix = spread or False ) )
    t = time.time()
    plan = OtProblem( SumOfDiracs( pb.x ), pb.target.exact ).solve( settings )
    s = plan.stats
    a = numpy.asarray( getattr( plan.cell_masses, "value", plan.cell_masses ) ).reshape( -1 )
    error = float( numpy.abs( a / pb.nu - 1 ).max() )
    return dict( scheme = spread or "sdot", converged = error <= 1.01 * TOL, status = str( s[ "status" ] ), error = error, matrices = int( s[ "nb_iter" ] ),
                 sweeps = int( s[ "nb_diag" ] ), wall = time.time() - t, **{ k: float( s[ k ] ) for k in ( "t_total", "t_diag", "t_majorant", "t_asm", "t_lin", "cost" ) if k in s } )


if __name__ == "__main__":
    name, n, seeds = sys.argv[ 1 ], int( sys.argv[ 2 ] ), range( *map( int, sys.argv[ 3 ].split( ":" ) ) )
    schemes = ( sys.argv[ 4 ] if len( sys.argv ) > 4 else "walls,cells,sdot" ).split( "," )
    max_iter = int( sys.argv[ 5 ] ) if len( sys.argv ) > 5 else 600
    out = Path( os.environ.get( "ERRAND_OUT_DIR" ) or sys.exit( "run with errand run -o" ) )
    if len( sys.argv ) > 6:                                   # ( the settings of `SpreadOptions::from_environment`, an experiment )
        os.environ[ "SDOT_SPREAD" ] = sys.argv[ 6 ]
    rows = [ ]
    for seed in seeds:
        pb = case( name, n, seed )
        for scheme in schemes:
            r = dict( case = name, n = n, seed = seed, **solve( pb, None if scheme == "sdot" else scheme, max_iter ) )
            rows.append( r )
            ( out / "rows.json" ).write_text( json.dumps( rows ) )
            print( f"ROW { name } { n } #{ seed } { scheme :6s} { 'ok ' if r[ 'converged' ] else 'NON' } { r[ 'matrices' ] :4d} matrices { r[ 'sweeps' ] :5d} sweeps { r[ 't_total' ] :7.1f} s "
                   f"( sweeps { r[ 't_diag' ] :.1f} linear { r[ 't_lin' ] :.1f} ) error { r[ 'error' ] :.1e} { r[ 'status' ] } { os.environ.get( 'SDOT_SPREAD', '' ) }", flush = True )
