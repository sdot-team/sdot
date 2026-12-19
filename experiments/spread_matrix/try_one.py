"""One solve printed iteration by iteration: `errand run --env numpy try_one.py bumps 1000 "fixed( 0.1, 1e-2 )"`"""
import sys, time
import rules
from cases import case
from newton import solve

if __name__ == "__main__":
    name, n, rule = sys.argv[ 1 ], int( sys.argv[ 2 ] ), sys.argv[ 3 ]
    pb = case( name, n )
    t = time.time()
    r = solve( pb, eval( rule, vars( rules ) ), max_iter = int( sys.argv[ 4 ] ) if len( sys.argv ) > 4 else 60, **eval( sys.argv[ 5 ] if len( sys.argv ) > 5 else '{}' ) )
    for k, h in enumerate( r.history ):
        print( f"{ k :3d} sigma { h.sigma :.4f} floor { h.floor :.1e} step { h.step :8.4f} ({ h.nb_masses :2d})  max { h.err_max :9.3e} l1 { h.err_l1 :.3e}  walk { h.walk_max :.2e} { h.walk_rms :.2e} revived { h.nb_revived }" )
    print( rule, "converged" if r.converged else "NOT converged", r.nb_iter, "matrices", r.nb_masses, "masses", f"{ time.time() - t :.1f} s" )
