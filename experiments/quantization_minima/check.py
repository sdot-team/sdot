"""The energy of `lattice` against finite differences, the hexagonal lattice, and sdot.    python check.py"""
import os, sys, time, warnings
os.environ.setdefault( "OMP_NUM_THREADS", "1" )
sys.path.insert( 0, os.path.dirname( os.path.abspath( __file__ ) ) )
import numpy as np
from lattice import descents, starts
from lattice.energy import HEXAGON, Energy

rng = np.random.default_rng( 0 )
x, box = starts.crystal( 12 )
for equal in ( True, False ):
    E = Energy( box, equal )
    print( "equal" if equal else "free ", "crystal: F / n / hexagon - 1 =", E.evaluate( x )[ 0 ] / len( x ) / HEXAGON - 1 )
    y = x + 0.12 * rng.normal( size = x.shape )
    F, g = E.evaluate( y ); H = E.hessian()
    v = rng.normal( size = x.shape ); h = 1e-5
    Fp, gp = E.evaluate( y + h * v ); Fm, gm = E.evaluate( y - h * v )
    print( "   gradient", np.sum( g * v ), ( Fp - Fm ) / ( 2 * h ) )
    fd = ( ( gp - gm ) / ( 2 * h ) ).ravel()
    print( "   hessian, relative error", np.linalg.norm( H @ v.ravel() - fd ) / np.linalg.norm( fd ), " largest eigenvalue / 2 =", np.linalg.eigvalsh( H )[ -1 ] / 2 )

z, box = starts.random( 32, rng )
E = Energy( box, True ); t = time.time(); F, g = E.evaluate( z )
print( "random n =", len( z ), "F", F, time.time() - t, "s,", E.nb_diagrams, "diagrams" )
if "sdot" in sys.argv:
    import sdot
    target = sdot.ConvexHull( [ [ 0, 0 ], [ box[ 0 ], 0 ], list( box ), [ 0, box[ 1 ] ] ] )
    print( "sdot      ", float( sdot.plan( sdot.SumOfDiracs( z ), target, periodicity = [ [ box[ 0 ], 0 ], [ 0, box[ 1 ] ] ] ).cost ) * len( z ) )
for name in descents.METHODS:
    E = Energy( box, True ); t = time.time()
    for it, ( y, F, g ) in zip( range( 201 ), descents.METHODS[ name ]( E, z ) ): pass
    print( f"{ name :9s} 200 it: excess { F / len( z ) / HEXAGON - 1 :.5f}  move { np.sqrt( np.mean( g ** 2 ) ) / 2 :.2e}  { time.time() - t :.1f} s  { E.nb_diagrams } diagrams" )
t = time.time(); y, F, lam, saddles = descents.finish( E, y )
print( f"finish: excess { F / len( z ) / HEXAGON - 1 :.5f} lowest { lam[ :4 ] } saddles { saddles }  { time.time() - t :.1f} s" )
