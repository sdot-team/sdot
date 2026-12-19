"""Diracs against diracs: a few iterations of the scheme, then the exact finish ( a network simplex on the candidates its weights give,
`bench/bench_discrete_continuation.py` ): `finish.py CASE N ITERS ...`"""

import sys
import time
from pathlib import Path

import numpy

sys.path.append( str( Path( __file__ ).resolve().parents[ 2 ] / "bench" ) )     # ( after: it has a `cases.py` too )
from bench_discrete_continuation import candidates, exact_from

import rules
from cases import case
from newton import solve

if __name__ == "__main__":
    name, n = sys.argv[ 1 ], int( sys.argv[ 2 ] )
    for iters in map( int, sys.argv[ 3: ] ):
        pb = case( name, n )
        t0 = time.time()
        w = numpy.zeros( n ) if iters == 0 else solve( pb, rules.fixed( 0.0, 1e-2 ), max_iter = iters ).weights
        t1 = time.time()
        cost, rounds, edges, _ = exact_from( pb.x, pb.target.y, candidates( pb.x, pb.target.y, w, 16 ) )
        print( f"ROW { name } { n } iters { iters :3d} ( { t1 - t0 :5.1f} s ) then simplex { time.time() - t1 :6.2f} s, { rounds } rounds, { edges } edges, cost { cost :.8f}", flush = True )
