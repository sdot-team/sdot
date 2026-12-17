"""Are the polycrystals met by optimal quantization true local minima, or only slow transients?

Uniform density on a torus where the perfect hexagonal lattice fits. A state is certified by the spectrum of the exact
Hessian once its gradient is null to rounding ( `lattice.descents.finish` ).

    errand run --env jax --cpus 10 --ram 12G 'experiments/quantization_minima/minima.py::relax'

    relax     from random points: three descents, two energies, several seeds and sizes
    grain     a turned disc in a perfect crystal: does it stay?
    shake     out of a polycrystal, with noise: annealed Lloyd, or local kicks kept when they pay
"""
from errand import experiment, Param


def in_parallel( work, tasks, cpus ):
    """`work( **task )` for each task, in processes: the list of `( task, result )`, as they end"""
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from multiprocessing import get_context
    import errand
    done = [ ]
    with ProcessPoolExecutor( cpus, get_context( "spawn" ) ) as pool:
        futures = { pool.submit( work, **task ): task for task in tasks }
        for f in as_completed( futures ):
            done.append( ( futures[ f ], f.result() ) )
            errand.step( " ".join( f"{ k }={ v }" for k, v in futures[ f ].items() ), done = len( done ) / len( tasks ) )
            row = { k: v for k, v in done[ -1 ][ 1 ].items() if isinstance( v, ( int, float, str ) ) }
            print( futures[ f ], { k: float( f"{ v:.4g}" ) if isinstance( v, float ) else v for k, v in row.items() }, flush = True )
    return done


def run_all( p, work, tasks ):
    """the tasks, and their results in `results.pkl`"""
    import os, pickle, sys
    from pathlib import Path
    for name in ( "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS" ):
        os.environ[ name ] = "1"                               # ( read by the processes started below )
    here = str( Path( __file__ ).resolve().parent )
    sys.path.insert( 0, here )
    os.environ[ "PYTHONPATH" ] = here + os.pathsep + os.environ.get( "PYTHONPATH", "" )
    import tasks as T
    done = in_parallel( getattr( T, work ), tasks, p.cpus )
    with open( p.out_dir / "results.pkl", "wb" ) as f:
        pickle.dump( done, f )
    p.results[ "tasks" ] = len( done )
    p.results[ "strict_minima" ] = sum( r[ "lowest" ] > 0 and r[ "saddles" ] >= 0 for _, r in done )
    p.results[ "with_defects" ] = sum( r[ "defects" ] > 0 for _, r in done )


if p := experiment( "relax", cpus = Param( 10 ), seeds = Param( 6 ) ):
    from itertools import product
    tasks = [ dict( side = 32, method = m, equal = e, seed = s ) for m, e, s in product( ( "lloyd", "nesterov", "lbfgs" ), ( True, False ), range( p.seeds ) ) ]
    tasks += [ dict( side = 16, method = "lbfgs", equal = True, seed = s ) for s in range( 4 * p.seeds ) ]
    tasks += [ dict( side = 64, method = "lbfgs", equal = True, seed = s ) for s in range( 3 ) ]
    run_all( p, "relax", tasks )

if p := experiment( "grain", cpus = Param( 10 ), side = Param( 36 ) ):
    from itertools import product
    run_all( p, "grain", [ dict( side = p.side, radius = r, degrees = a ) for r, a in product( ( 2.5, 4, 6, 8, 11 ), ( 3, 6, 10, 15, 20, 25, 30 ) ) ] )

if p := experiment( "shake", cpus = Param( 10 ), seeds = Param( 3 ), side = Param( 32 ) ):
    from itertools import product
    tasks = [ dict( kind = "anneal", amplitude = a, side = p.side, seed = s ) for a, s in product( ( 0.0, 0.05, 0.1, 0.15, 0.2, 0.25 ), range( p.seeds ) ) ]
    tasks += [ dict( kind = "kicks", amplitude = a, side = p.side, seed = s ) for a, s in product( ( 0.1, 0.2, 0.35 ), range( p.seeds ) ) ]
    run_all( p, "shake", tasks )

if p := experiment( "repel", cpus = Param( 10 ), seeds = Param( 3 ), side = Param( 32 ) ):
    from itertools import product
    run_all( p, "shake", [ dict( kind = "repel", amplitude = a, side = p.side, seed = s ) for a, s in product( ( 0.15, 0.25, 0.4 ), range( p.seeds ) ) ] )
