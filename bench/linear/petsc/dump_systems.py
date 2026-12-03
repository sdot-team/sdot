"""The linear systems of whole Newton solves, written by the card ( `SDOT_CARD_LIN_DUMP`, `gpu/Linear2D.cuh::dump_system` ), for the
PETSc benchmark ( `README.md` here ). One process per case: the dump counter and the prefix are read once per process.

    errand run --env lmo-jax --cpus 4 --ram 8G sdot-ffi/bench/linear/petsc/dump_systems.py case=uniform dim=3 n=100000 out=/data/petsc-systems

Written to `<out>/<case>_<k>.bin` ( gigabytes at 1e6: `out=` a directory out of the project, not the run's own which comes back ); systems of the warm-up are not written ( there is no warm-up: compilation is not timed here ).
"""
import errand
import os, sys, glob

kv = dict( a.split( "=", 1 ) for a in sys.argv[ 1: ] )
case, dim, n = kv.get( "case", "uniform" ), int( kv.get( "dim", 2 ) ), int( kv.get( "n", 100_000 ) )
label = f"{ case }{ dim }d_{ n }" if case == "uniform" else f"{ case }_{ n }"
out = kv.get( "out" ) or os.environ.get( "ERRAND_OUT_DIR", "." )
os.makedirs( out, exist_ok = True )
os.environ[ "SDOT_CARD_LIN_DUMP" ] = os.path.join( out, label )
sys.path.insert( 0, os.path.join( os.path.dirname( os.path.abspath( __file__ ) ), "..", ".." ) )

import numpy, cases
from sdot import Image, Iterative, OtProblem, SumOfDiracs, Tuning

name = f"uniform{ dim }d" if case == "uniform" else case
pos, w, d = cases.case( name, n = n if case == "uniform" else None )
pb = OtProblem( SumOfDiracs( pos ), Image( values = numpy.ones( ( 1, ) * d ), origin = [ 0.0 ] * d, pixel_frame = numpy.eye( d ) ) )
sol = pb.solve( Iterative( tol = 0.0, max_iter = 100, continuation = "never", on_failure = "ignore", precision = "fp64",
                           tuning = Tuning( step = "auto", mass_rtol = 1e-6 ) ) )
st = sol.stats
files = sorted( glob.glob( os.environ[ "SDOT_CARD_LIN_DUMP" ] + "_*.bin" ) )
print( label, "n", len( pos ), "status", st[ "status" ], "newton iterations", st[ "nb_iter" ], "linear iterations", st[ "lin_nb_iter" ], "systems", len( files ) )
errand.result( label = label, status = st[ "status" ], nb_iter = int( st[ "nb_iter" ] ), lin_nb_iter = int( st[ "lin_nb_iter" ] ), systems = len( files ),
               t_lin = float( st[ "t_lin" ] ), t_diag = float( st[ "t_diag" ] ), bytes = sum( os.path.getsize( f ) for f in files ) )
