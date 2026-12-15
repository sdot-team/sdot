"""where the time of one `SumOfDiracs -> SumOfGaussians` solve goes ( `bench_discrete_gaussians.py` ): the solver's own
trace and timings, for a few widths `c h`, each solved twice ( the first may compile )"""
import os
import sys
import time

if "cpu" in sys.argv[ 2: ]:
    os.environ[ "LOOM_DEVICE" ] = "cpu"

import numpy

from sdot import Iterative, OtProblem, SumOfDiracs, SumOfGaussians

n = int( float( sys.argv[ 1 ] ) ) if len( sys.argv ) > 1 else 1000
rng = numpy.random.default_rng( 0 )
x, y = rng.random( ( n, 2 ) ), rng.random( ( n, 2 ) )
for c in ( 1.0, 1.0, 0.25 ):
    s = c * n ** -0.5
    t = time.perf_counter()
    density = SumOfGaussians( y, numpy.full( n, s ), support_sigmas = None, support_box = ( [ 0.0, 0.0 ], [ 1.0, 1.0 ] ) )
    p = OtProblem( SumOfDiracs( x ), density ).solve( Iterative( on_failure = "ignore" ), verbose = "trace" in sys.argv[ 2: ] )
    st = dict( p.stats )
    print( f"=== n={ n } c={ c } wall={ time.perf_counter() - t :.2f} s", { k: v for k, v in st.items() if k.startswith( "t_" ) or "nb_" in k or "status" in k }, flush = True )
