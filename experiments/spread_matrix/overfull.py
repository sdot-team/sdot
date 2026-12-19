"""Were the cells that a step empties too full just before? `overfull.py CASE N SEED MAX_ITER [ 'k=v ...' ]`: one solve with every
iteration written out ( `spread/Dump.h` ), then, per iteration, the cells that held mass and hold nothing after the step, by how full
they were ( a / nu before the step ). Rows in `$ERRAND_OUT_DIR/overfull.json`; the dumps are removed."""
import json, os, shutil, subprocess, sys
from pathlib import Path

import numpy

BINS = [ 0, 0.1, 1, 3, 10, 1e300 ]                       # a / nu before the step
NAMES = [ "< 0.1", "0.1 – 1", "1 – 3", "3 – 10", "> 10" ]


def read( path ):
    v = numpy.fromfile( path, dtype = numpy.float64 )
    n = int( v[ 0 ] )
    t, sigma = v[ 1 ], v[ 2 ]
    w, d, a, after, fill, need, raised = v[ 3: 3 + 7 * n ].reshape( 7, n )
    return dict( t = t, sigma = sigma, w = w, d = d, a = a, after = after, raised = raised > 0, pos = v[ 3 + 7 * n: ].reshape( n, 2 ) )


def owners( pos, w, points ):
    """the cell of the power diagram of each point: `|y - x|^2 - w = |( y, 0 ) - ( x, sqrt( C - w ) )|^2 - C`, a nearest neighbour"""
    from scipy.spatial import cKDTree
    lift = numpy.sqrt( w.max() + 1e-12 - w )
    return cKDTree( numpy.column_stack( [ pos, lift ] ) ).query( numpy.column_stack( [ points, numpy.zeros( len( points ) ) ] ) )[ 1 ]


def who_takes( it, nu, grid ):
    """the pixels of the cells too full ( a > 3 nu ) that the step empties: to whom they go, raised cells or not ( in mass )"""
    N = len( grid )
    ij = numpy.argwhere( grid > 1e-3 * grid.mean() )
    points, mass = ( ij + 0.5 ) / N, grid[ ij[ :, 0 ], ij[ :, 1 ] ]
    before = owners( it[ "pos" ], it[ "w" ], points )
    after = owners( it[ "pos" ], it[ "w" ] + it[ "t" ] * it[ "d" ], points )
    victims = ( it[ "a" ] > 3 * nu ) & ( it[ "after" ] <= 1e-6 * nu )
    lost = victims[ before ]
    to_raised = it[ "raised" ][ after[ lost ] ]
    to_victim = victims[ after[ lost ] ]
    m = mass[ lost ]
    total = m.sum()
    return dict( raised = float( m[ to_raised ].sum() / total ), other_victims = float( m[ to_victim ].sum() / total ),
                 rest = float( m[ ~to_raised & ~to_victim ].sum() / total ), nb_takers = int( len( numpy.unique( after[ lost ] ) ) ), nb_victims = int( victims.sum() ) ) if total > 0 else None


def emptied_by_fullness( it, nu ):
    full = it[ "a" ] / nu
    emptied = ( it[ "a" ] > 0 ) & ( it[ "after" ] <= 1e-6 * nu )
    counts = numpy.histogram( full[ emptied ], BINS )[ 0 ]
    among = numpy.histogram( full[ it[ "a" ] > 0 ], BINS )[ 0 ]
    return int( emptied.sum() ), counts.tolist(), among.tolist(), float( it[ "a" ][ emptied ].sum() )


if __name__ == "__main__":
    name, n, seed, max_iter = sys.argv[ 1 ], int( sys.argv[ 2 ] ), sys.argv[ 3 ], sys.argv[ 4 ]
    out = Path( os.environ.get( "ERRAND_OUT_DIR" ) or sys.exit( "run with errand run -o" ) )
    env = dict( os.environ, SDOT_SPREAD = sys.argv[ 5 ] if len( sys.argv ) > 5 else "" )
    subprocess.run( [ sys.executable, str( Path( __file__ ).with_name( "dump_run.py" ) ), name, str( n ), seed, max_iter ], env = env, check = True, cwd = out )
    dump, nu = out / "dump", 1.0 / n
    grid = numpy.load( dump / "grid.npy" ).astype( numpy.float64 )
    rows = [ ]
    for k in range( int( max_iter ) ):
        path = dump / f"it-{ k }.bin"
        if not path.exists(): break
        it = read( path )
        nb, counts, among, mass = emptied_by_fullness( it, nu )
        rows.append( dict( it = k, t = it[ "t" ], sigma = it[ "sigma" ], emptied = nb, by_fullness = counts, cells_by_fullness = among, mass_lost = mass / nu, raised = int( it[ "raised" ].sum() ) ) )
        if k % 10 == 5:
            rows[ -1 ][ "who_takes" ] = who_takes( it, nu, grid )
            print( f"it { k :3d} the pixels of the emptied cells too full go to: { rows[ -1 ][ 'who_takes' ] }", flush = True )
        print( f"it { k :3d} t { it[ 't' ] :.2e} emptied { nb :6d} by a/nu { dict( zip( NAMES, counts ) ) } among { dict( zip( NAMES, among ) ) } raised { rows[ -1 ][ 'raised' ] }", flush = True )
    ( out / "overfull.json" ).write_text( json.dumps( rows ) )
    shutil.rmtree( dump )
