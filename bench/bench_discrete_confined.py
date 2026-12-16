"""GAUSSIANS CONFINED TO THEIR PIXEL, as a `Mesh( degree = 0 )` with fine leaves only near the points ( prototype ).

After the pixel level ( `bench_discrete_quadtree.py` ), the density of an occupied pixel `p` is
    rho_p = ( 1 - phi ) * g_p / Z_p  +  phi / area( p )                      ( times the mass of the pixel, count / n )
with `g_p` the sum of the gaussians of width `s` of the points of `p`, `Z_p` its integral on `p`, so that the mass of every
pixel is that of the pixel level for all `s`. The uniform part `phi` is what keeps the Newton matrix invertible when a cell
boundary falls where the gaussians are nil. The leaves are squares halved while they are larger than `ratio * s` and within
`3 s` of a point of their pixel. `s` goes from the pixel size down by `sqrt( 2 )` per stage; at each, a solve from the weights of
the one before, then the end is judged as in `bench_discrete_quadtree.py`.

    errand run -o --env lmo-torch --cpus 16 --ram 24G sdot-ffi/bench/bench_discrete_confined.py --ns=1000 --phis=1e-2,1e-4
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

if "cpu" in os.environ.get( "QT_DEVICE", "cpu" ):
    os.environ.setdefault( "LOOM_DEVICE", "cpu" )

import numpy
from scipy.spatial import cKDTree

from sdot import Iterative, Mesh, OtProblem, SumOfDiracs, Tuning

sys.path.insert( 0, str( Path( __file__ ).parent ) )
from bench_discrete_continuation import candidates, clouds, exact_from, host
from bench_discrete_quadtree import image, mesh_of, run


def pixel_points( y, R, kmax ):
    """`P[ pixel, k, 2 ]` the points of each pixel ( padded with NaN ) and the count"""
    pix = numpy.minimum( ( y * R ).astype( int ), R - 1 )
    flat = pix[ :, 0 ] * R + pix[ :, 1 ]
    order = numpy.argsort( flat, kind = "stable" )
    cnt = numpy.bincount( flat, minlength = R * R )
    P = numpy.full( ( R * R, kmax, 2 ), numpy.nan )
    start = numpy.concatenate( [ [ 0 ], numpy.cumsum( cnt ) ] )
    pos = numpy.arange( len( y ) ) - start[ flat[ order ] ]
    P[ flat[ order ], pos ] = y[ order ]
    return P, cnt


def leaves_at( P, cnt, R, s, ratio ):
    """( x0, y0, size, pixel ) of the leaves for the width `s`"""
    occ = numpy.nonzero( cnt > 0 )[ 0 ]
    sz = 1 / R
    x0, y0, pix = ( occ // R ) * sz, ( occ % R ) * sz, occ
    size = numpy.full( len( occ ), sz )
    done = [ ]
    while len( x0 ):
        c = numpy.stack( [ x0 + size / 2, y0 + size / 2 ], 1 )
        d = numpy.nanmin( numpy.sqrt( ( ( P[ pix ] - c[ :, None, : ] ) ** 2 ).sum( 2 ) ), axis = 1 )
        split = ( size > ratio * s ) & ( d < 3 * s + 0.71 * size )
        done.append( numpy.stack( [ x0[ ~split ], y0[ ~split ], size[ ~split ], pix[ ~split ] ], 1 ) )
        x0, y0, size, pix = x0[ split ], y0[ split ], size[ split ] / 2, pix[ split ]
        x0 = numpy.concatenate( [ x0, x0 + size, x0, x0 + size ] )
        y0 = numpy.concatenate( [ y0, y0, y0 + size, y0 + size ] )
        pix, size = numpy.tile( pix, 4 ), numpy.tile( size, 4 )
    return numpy.concatenate( done )


def mesh_confined( y, P, cnt, R, s, ratio, phi, n ):
    L = leaves_at( P, cnt, R, s, ratio )
    x0, y0, size, pix = L.T
    pix = pix.astype( int )
    c = numpy.stack( [ x0 + size / 2, y0 + size / 2 ], 1 )
    g = numpy.nansum( numpy.exp( -( ( P[ pix ] - c[ :, None, : ] ) ** 2 ).sum( 2 ) / ( 2 * s * s ) ), axis = 1 )
    Z = numpy.bincount( pix, weights = g * size ** 2, minlength = len( cnt ) )                       # integral of g on each pixel
    dens = ( 1 - phi ) * g / Z[ pix ] + phi * R * R                                                  # unit mass per pixel
    dens = dens * cnt[ pix ] / n
    empty = numpy.nonzero( cnt == 0 )[ 0 ]
    ex, ey = ( empty // R ) / R, ( empty % R ) / R
    allL = numpy.concatenate( [ numpy.stack( [ x0, y0, size, dens * size ** 2 * n ], 1 ), numpy.stack( [ ex, ey, numpy.full( len( empty ), 1 / R ), numpy.zeros( len( empty ) ) ], 1 ) ] )
    return mesh_of( allL, n ), len( L )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument( "--ns", default = "1000" )
    ap.add_argument( "--kinds", default = "uniform,clusters" )
    ap.add_argument( "--phis", default = "1e-2,1e-4" )
    ap.add_argument( "--ratio", type = float, default = 1.0 )
    ap.add_argument( "--stages", type = int, default = 9 )
    ap.add_argument( "--step", type = float, default = 2 ** 0.5, help = "sigma is divided by this at each stage" )
    ap.add_argument( "--finish", type = int, default = 16, help = "neighbours kept per point for the exact finish ( 0: none )" )
    a = ap.parse_args()
    out = os.environ.get( "ERRAND_OUT_DIR" ) or sys.exit( "run with errand -o" )
    rows = [ ]

    def add( **row ):
        rows.append( row )
        ( Path( out ) / "rows.json" ).write_text( json.dumps( rows, indent = 1 ) )
        print( "  ".join( f"{ k }={ v :.4g}" if isinstance( v, float ) else f"{ k }={ v }" for k, v in row.items() ), flush = True )

    x, y = clouds( "uniform", 300, numpy.random.default_rng( 1 ) )
    run( x, image( y, 8, 1.0 ), None )
    P0, c0 = pixel_points( y, 16, 8 )
    run( x, mesh_confined( y, P0, c0, 16, 0.05, 1.0, 1e-2, 300 )[ 0 ], None )                         # compilations

    for kind in a.kinds.split( "," ):
        for n in ( int( float( v ) ) for v in a.ns.split( "," ) ):
            x, y = clouds( kind, n, numpy.random.default_rng( 0 ) )
            r = 1 << int( round( numpy.log2( numpy.sqrt( n ) ) ) )
            R = 2 * r
            w = None
            for name, d in ( ( "img r/4", image( y, max( r // 4, 2 ), 1.0 ) ), ( "img r", image( y, r, 1.0 ) ), ( "pixels r", image( y, r, 0.0 ) ), ( "pixels 2r", image( y, R, 0.0 ) ) ):
                w, st, t = run( x, d, w )
            w_pix = w
            P, cnt = pixel_points( y, R, int( numpy.bincount( numpy.minimum( ( y * R ).astype( int ), R - 1 ) @ [ R, 1 ] ).max() ) )
            tree = cKDTree( y )
            _, _, _, T = exact_from( x, y, candidates( x, y, w, 32 ) )
            exact = tree.query( T )[ 1 ]
            for phi in ( float( v ) for v in a.phis.split( "," ) ):
                w = w_pix
                for k in range( a.stages ):
                    s = ( 1 / R ) * a.step ** ( -k )
                    M, nl = mesh_confined( y, P, cnt, R, s, a.ratio, phi, n )
                    w2, st, t = run( x, M, w, 1e-3 )
                    ok = str( st[ "status" ] ).startswith( "converged" )
                    near1 = candidates( x, y, w2, 1 ).reshape( -1 )
                    fin = { }
                    if a.finish:
                        t0 = time.time()
                        _, rounds, edges, _ = exact_from( x, y, candidates( x, y, w2, a.finish ) )
                        fin = dict( fin_t = time.time() - t0, fin_rounds = rounds, fin_edges = edges )
                    add( kind = kind, n = n, phi = phi, k = k, **fin, s_over_h = s * numpy.sqrt( n ), leaves = nl, status = str( st[ "status" ] ), nb_iter = int( st[ "nb_iter" ] ), t = t,
                         hit = float( ( near1[ exact ] == numpy.arange( n ) ).mean() ) )
                    if not ok:
                        break
                    w = w2
