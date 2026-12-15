"""PIXELS WITHOUT CONVOLUTION, THEN SUBDIVIDED PIXELS: the end of the image continuation for discrete-discrete transport.

1. images of the target points ( histogram smoothed by `s` pixels ), as `bench_discrete_continuation.py`;
2. the pixel level: the SAME histogram with no smoothing ( the integral of the diracs on each pixel );
3. a quadtree: every pixel holding more than one point is split in four, down to leaves holding one point at most, the
   density being `count / n / area` on a leaf ( a `Mesh( degree = 0 )` of two triangles per leaf ); each level is solved from the
   weights of the one before.

Each stage reports its Newton iterations and time; the end is judged as before: the candidates of the final weights and the exact
network simplex ( rounds, edges ), and the share of the points whose nearest lifted neighbour is already the exact image.

    errand run -o --env lmo-torch --cpus 16 --ram 16G sdot-ffi/bench/bench_discrete_quadtree.py --ns=1000,10000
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
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

from sdot import Image, Iterative, Mesh, OtProblem, SumOfDiracs, Tuning

sys.path.insert( 0, str( Path( __file__ ).parent ) )
from bench_discrete_continuation import candidates, clouds, exact_from, host


def run( x, density, w, mass_rtol = 1e-2, continuation = "auto" ):
    t = time.perf_counter()
    s = Iterative( tol = 0.0, max_iter = 200, weights0 = w, on_failure = "ignore", continuation = continuation, tuning = Tuning( mass_rtol = mass_rtol ) )
    p = OtProblem( SumOfDiracs( x ), density ).solve( s )
    return host( p.weights ).reshape( -1 ), p.stats, time.perf_counter() - t


def image( y, res, s ):
    h = numpy.histogram2d( y[ :, 0 ], y[ :, 1 ], bins = res, range = [ [ 0, 1 ], [ 0, 1 ] ] )[ 0 ]
    if s > 0:
        h = gaussian_filter( h, s, mode = "nearest" )
    return Image( values = h + 1e-6 * h.mean(), origin = [ 0.0, 0.0 ], pixel_frame = numpy.eye( 2 ) / res )


def quadtree( y, res, max_depth = 12 ):
    """leaves ( x0, y0, size, count ) of the quadtree started from the `res x res` pixels; a leaf holds at most one point"""
    leaves, stack = [ ], [ ( i / res, j / res, 1 / res, numpy.arange( len( y ) ) ) for i in range( res ) for j in range( res ) ]
    ij = None
    while stack:
        x0, y0, sz, idx = stack.pop()
        idx = idx[ ( y[ idx, 0 ] >= x0 ) & ( y[ idx, 0 ] < x0 + sz ) & ( y[ idx, 1 ] >= y0 ) & ( y[ idx, 1 ] < y0 + sz ) ] if idx is not None else idx
        if len( idx ) <= 1 or sz < 2.0 ** -max_depth:
            leaves.append( ( x0, y0, sz, len( idx ) ) )
            continue
        for a in ( 0, 1 ):
            for b in ( 0, 1 ):
                stack.append( ( x0 + a * sz / 2, y0 + b * sz / 2, sz / 2, idx ) )
    return numpy.array( leaves )


def mesh_of( leaves, n ):
    x0, y0, sz, cnt = leaves.T
    k = len( leaves )
    nodes = numpy.stack( [ numpy.stack( [ x0, y0 ], 1 ), numpy.stack( [ x0 + sz, y0 ], 1 ), numpy.stack( [ x0 + sz, y0 + sz ], 1 ), numpy.stack( [ x0, y0 + sz ], 1 ) ], 1 ).reshape( -1, 2 )
    base = 4 * numpy.arange( k )[ :, None ]
    tri = numpy.concatenate( [ base + [ 0, 1, 2 ], base + [ 0, 2, 3 ] ] )
    dens = cnt / n / sz ** 2
    dens = dens + 1e-6 * dens.mean()                                                 # ( no empty region )
    values = numpy.concatenate( [ numpy.repeat( dens[ :, None ], 3, 1 ) ] * 2 )
    return Mesh( nodes = nodes, simplices = tri, values = values, degree = 0 )


def pixel_levels( y, R, m, sigma ):
    """leaves of the continuation INSIDE the pixels of an `R x R` grid: the occupied pixels are cut in `m x m`, their points
    histogrammed there and smoothed by `sigma` sub-cells WITHOUT crossing the pixel ( the count of each pixel is kept ); the empty
    pixels stay one leaf. Returns ( x0, y0, size, count ) of the leaves"""
    C = numpy.histogram2d( y[ :, 0 ], y[ :, 1 ], bins = R, range = [ [ 0, 1 ], [ 0, 1 ] ] )[ 0 ]
    occ = C > 0
    ii, jj = numpy.nonzero( occ )
    H = numpy.histogram2d( y[ :, 0 ], y[ :, 1 ], bins = R * m, range = [ [ 0, 1 ], [ 0, 1 ] ] )[ 0 ].reshape( R, m, R, m ).transpose( 0, 2, 1, 3 )[ ii, jj ]
    if sigma > 0:
        H = gaussian_filter( H, ( 0, sigma, sigma ), mode = "nearest" )
    H = H * ( C[ ii, jj ] / H.sum( ( 1, 2 ) ) )[ :, None, None ]
    a, b = numpy.meshgrid( numpy.arange( m ), numpy.arange( m ), indexing = "ij" )
    sz = 1 / ( R * m )
    x0 = ( ii[ :, None, None ] * m + a[ None ] ) * sz
    y0 = ( jj[ :, None, None ] * m + b[ None ] ) * sz
    full = numpy.stack( [ x0.reshape( -1 ), y0.reshape( -1 ), numpy.full( x0.size, sz ), H.reshape( -1 ) ], 1 )
    ei, ej = numpy.nonzero( ~occ )
    empty = numpy.stack( [ ei / R, ej / R, numpy.full( len( ei ), 1 / R ), numpy.zeros( len( ei ) ) ], 1 )
    return numpy.concatenate( [ full, empty ] )


def continuation_in_pixels( x, y, R, w, add, kind, n, levels ):
    for m, sg in levels:
        leaves = pixel_levels( y, R, m, sg )
        w, st, t = run( x, mesh_of( leaves, n ), w, 1e-3 )
        add( kind = kind, n = n, stage = f"in-pixel m={ m } s={ sg }", leaves = len( leaves ), status = str( st[ "status" ] ), nb_iter = int( st[ "nb_iter" ] ), t = t )
        if str( st[ "status" ] ) != "converged" and str( st[ "status" ] ) != "converged (aggregated)":
            break
    return w


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument( "--ns", default = "1000" )
    ap.add_argument( "--kinds", default = "uniform,clusters" )
    ap.add_argument( "--inpixel", default = "", help = "continuation inside the pixels, e.g. 2:1,4:2,4:1,8:2,8:1 ( m:sigma )" )
    a = ap.parse_args()
    out = os.environ.get( "ERRAND_OUT_DIR" ) or sys.exit( "run with errand -o" )
    rows = [ ]

    def add( **row ):
        rows.append( row )
        ( Path( out ) / "rows.json" ).write_text( json.dumps( rows, indent = 1 ) )
        print( "  ".join( f"{ k }={ v :.4g}" if isinstance( v, float ) else f"{ k }={ v }" for k, v in row.items() ), flush = True )

    x, y = clouds( "uniform", 500, numpy.random.default_rng( 1 ) )
    run( x, image( y, 8, 1.0 ), None )
    run( x, mesh_of( quadtree( y, 4 ), 500 ), None )                                  # compilations

    for kind in a.kinds.split( "," ):
        for n in ( int( float( v ) ) for v in a.ns.split( "," ) ):
            x, y = clouds( kind, n, numpy.random.default_rng( 0 ) )
            r = 1 << int( round( numpy.log2( numpy.sqrt( n ) ) ) )                    # a power of two near sqrt( n )
            w, T0 = None, time.perf_counter()
            stages = [ ( "img r/4 s=1", image( y, max( r // 4, 2 ), 1.0 ) ), ( "img r s=1", image( y, r, 1.0 ) ), ( "pixels r", image( y, r, 0.0 ) ),
                       ( "pixels 2r", image( y, 2 * r, 0.0 ) ) ]
            for name, d in stages:
                w, st, t = run( x, d, w )
                add( kind = kind, n = n, stage = name, status = str( st[ "status" ] ), nb_iter = int( st[ "nb_iter" ] ), t = t )
            w_pix = w
            if a.inpixel:
                lv = [ ( int( q.split( ":" )[ 0 ] ), float( q.split( ":" )[ 1 ] ) ) for q in a.inpixel.split( "," ) ]
                tq0 = time.perf_counter()
                w = continuation_in_pixels( x, y, 2 * r, w, add, kind, n, lv )
                add( kind = kind, n = n, stage = "in-pixel total", t = time.perf_counter() - tq0 )
                tree = cKDTree( y )
                _, _, e0, T = exact_from( x, y, candidates( x, y, w, 32 ) )
                exact = tree.query( T )[ 1 ]
                near1 = candidates( x, y, w, 1 ).reshape( -1 )
                _, _, e8, _ = exact_from( x, y, candidates( x, y, w, 8 ) )
                add( kind = kind, n = n, stage = "end in-pixel", hit = float( ( near1[ exact ] == numpy.arange( n ) ).mean() ), edges_k8 = e8 )
                continue
            tq = time.perf_counter()
            leaves = quadtree( y, r )
            M = mesh_of( leaves, n )
            t_build = time.perf_counter() - tq
            w, st, t = run( x, M, w, 1e-3 )
            add( kind = kind, n = n, stage = "quadtree", leaves = len( leaves ), status = str( st[ "status" ] ), nb_iter = int( st[ "nb_iter" ] ), t = t, t_build = t_build )
            total = time.perf_counter() - T0
            tree = cKDTree( y )
            cost, rounds, edges, T = exact_from( x, y, candidates( x, y, w, 32 ) )
            assert rounds > 0
            exact = tree.query( T )[ 1 ]
            for name, ww in ( ( "pixels", w_pix ), ( "quadtree", w ) ):
                near1 = candidates( x, y, ww, 1 ).reshape( -1 )
                _, _, edges2, _ = exact_from( x, y, candidates( x, y, ww, 8 ) )
                add( kind = kind, n = n, stage = "end " + name, hit = float( ( near1[ exact ] == numpy.arange( n ) ).mean() ), edges_k8 = edges2 )
