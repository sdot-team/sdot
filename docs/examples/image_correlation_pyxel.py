"""The reference of `image-correlation.md`: the same images, the same draws of the noise and the same meshes, given to pyxel
( https://github.com/jcpassieux/pyxel ), a finite element DIC library: gray level conservation, modified Gauss-Newton,
initialized by its multiscale ( image pyramid ) step. Writes `image-correlation-pyxel.json`, which `image_correlation.py table`
reads with its own results.

    python docs/examples/image_correlation_pyxel.py          # in an environment with pyxel ( pip install pyxel-dic ), not sdot
    python docs/examples/image_correlation_pyxel.py speckle  # the speckle seen through a window
"""
import json
import sys
import time
import types
from pathlib import Path

import numpy as np
import pyxel as px

sys.modules.setdefault( "sdot", types.ModuleType( "sdot" ) )      # ( the images and the noise need numpy only )
sys.path.insert( 0, str( Path( __file__ ).resolve().parent ) )
import image_correlation as ic                                     # noqa: E402

N, H = ic.N, ic.H


def to_pyxel( values ):
    """a pyxel image of `values` `[ x, y ]`: rows downwards, columns to the right, pixel centers at integer coordinates"""
    im = px.Image( "none.npy" )
    im.pix = np.ascontiguousarray( values.T[ ::-1, : ], dtype = float )
    return im


def pyxel_mesh( nx, ny, roi = None, n = N ):
    """a Q4 mesh of `nx` x `ny` elements over `roi` ( `ic.ROI` ), in pyxel's frame ( pixels, y upwards ), and its camera, for
    images of `n` x `n` pixels"""
    roi = ic.ROI if roi is None else roi
    u = roi[ :, 0 ] * n - 0.5
    v = n - 0.5 - roi[ ::-1, 1 ] * n
    roi = np.array( [ [ u[ 0 ], v[ 0 ] ], [ u[ 1 ], v[ 1 ] ] ] )
    m, cam = px.MeshFromROI( roi, ( roi[ 1 ] - roi[ 0 ] ) / [ nx, ny ] * ( 1 - 1e-9 ), typel = 3 )
    m.Connectivity()
    return m, cam


def nodal_error_px( m, U, truth = None, n = N ):
    """the root mean square of the error on the nodal displacements, in pixels, against `truth( X )` ( `ic.displacement` )"""
    h = 1 / n
    nodes = np.c_[ ( m.n[ :, 0 ] + 0.5 ) * h, ( m.n[ :, 1 ] + n - 0.5 ) * h ]
    u = np.c_[ U[ m.conn[ :, 0 ] ], U[ m.conn[ :, 1 ] ] ] * h
    return float( np.sqrt( ( ( u - ( truth or ic.displacement )( nodes ) ) ** 2 ).sum( 1 ).mean() ) / h )


def correlate( f, g, nx, ny, roi = None, n = N ):
    """pyxel's usual workflow on one mesh: multiscale initialization, then Gauss-Newton"""
    m, cam = pyxel_mesh( nx, ny, roi, n )
    m.DICIntegration( cam )
    U0 = px.MultiscaleInit( f, g, m, cam, scales = [ 3, 2, 1 ] )
    U, res = px.Correlate( f, g, m, cam, U0 = U0, disp = False )
    return m, U


if __name__ == "__main__":
    speckle = len( sys.argv ) > 1 and sys.argv[ 1 ] == "speckle"          # the speckle seen through a window
    nb_seeds = int( sys.argv[ -1 ] ) if len( sys.argv ) > 1 and sys.argv[ -1 ].isdigit() else 8
    path = ic.OUT / ( "image-correlation-speckle-pyxel.json" if speckle else "image-correlation-pyxel.json" )
    rows = [ ]
    f0, g0 = ic.speckle_images() if speckle else ic.images()
    meshes = ( ( 2, 2 ), ( 4, 4 ), ( 8, 8 ) ) if speckle else ( ( 2, 1 ), ( 4, 2 ), ( 8, 4 ) )
    case = dict( roi = ic.SPECKLE_ROI, n = ic.SPECKLE_N ) if speckle else { }
    truth = ic.speckle_displacement if speckle else None
    for photons in ic.NOISE_LEVELS:
        for seed in range( nb_seeds if photons else 1 ):
            rng = np.random.default_rng( 1000 + seed )                 # the draws of `image_correlation.study`
            f, g = ic.noisy( f0, photons, rng ), ic.noisy( g0, photons, rng )
            t0 = time.perf_counter()
            levels = [ nodal_error_px( *correlate( to_pyxel( f ), to_pyxel( g ), nx, ny, **case ), truth, case.get( "n", N ) ) for nx, ny in meshes ]
            rows.append( dict( kind = "image", method = "pyxel", photons = photons, seed = seed, levels = levels, failure = None,
                               time = time.perf_counter() - t0 ) )
            print( f"photons { photons } seed { seed } pyxel error by level " + " ".join( f"{ e :.4f}" for e in levels ) +
                   f" px  { rows[ -1 ][ 'time' ] :.1f}s", flush = True )
            path.write_text( json.dumps( rows ) )
