"""One solve of the scheme with every iteration written out ( `spread/Dump.h` ): `dump_run.py CASE N SEED MAX_ITER`, into `$ERRAND_OUT_DIR/dump`"""
import os, sys
from pathlib import Path

import numpy

from sdot import Iterative, OtProblem, SumOfDiracs, Tuning

from cases import case

name, n, seed, max_iter = sys.argv[ 1 ], int( sys.argv[ 2 ] ), int( sys.argv[ 3 ] ), int( sys.argv[ 4 ] )
out = Path( os.environ.get( "ERRAND_OUT_DIR" ) or sys.exit( "run with errand run -o" ) ) / "dump"
out.mkdir( exist_ok = True )
os.environ[ "SDOT_SPREAD_DUMP" ] = str( out )
pb = case( name, n, seed )
numpy.save( out / "grid.npy", pb.target.grid.astype( numpy.float32 ) )
plan = OtProblem( SumOfDiracs( pb.x ), pb.target.exact ).solve( Iterative( tol = 0.0, max_iter = max_iter, on_failure = "ignore", tuning = Tuning( mass_rtol = 1e-3, spread_matrix = True ) ) )
print( plan.stats[ "status" ], plan.stats[ "nb_iter" ] )
