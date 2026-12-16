"""Floor on the density for the MATRIX only ( Hugo, 2026-12-16 ): the pixel-confined gaussian continuation of
`bench_discrete_confined.py`, with a Newton written here whose masses ( the right-hand side ) come from the true density and whose
matrix ( `hessian_rows` ) comes from the same density plus a uniform floor `phi` in each occupied pixel.  Compared with the floor in
both ( what `bench_discrete_confined.py` does through `OtProblem` ) and with no floor.  Run: `errand run -o ... --ns=1000`."""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import loom
import numpy
import scipy.sparse as sp
import scipy.sparse.linalg as spl
from scipy.spatial import cKDTree

sys.path.insert( 0, str( Path( __file__ ).parent ) )
from bench_discrete_continuation import candidates, clouds, exact_from, host
from bench_discrete_confined import mesh_confined, pixel_points
from bench_discrete_quadtree import image, run

if __name__ == "__main__":
    pass


def tohost( a ):
    a = getattr( a, "value", a )
    return numpy.asarray( a.detach().cpu() if hasattr( a, "cpu" ) else a )


def newton( x, M_true, M_hess, w, tol = 1e-3, max_iter = 100 ):
    """damped Newton on the weights: masses of `M_true`, matrix of `M_hess`. `( weights, iterations, converged )`"""
    from sdot.PowerDiagram import PowerDiagram
    n = len( x )
    nu = 1.0 / n
    M_true, M_hess = loom.stop_gradient( M_true._loom_obj ), loom.stop_gradient( M_hess._loom_obj )

    def meas( w ):
        with loom.concrete_eval():
            return tohost( PowerDiagram( x, weights = w, distribution = M_true, kernel_dtype = "FP64" ).measures ).reshape( -1 )

    def jac( w ):
        with loom.concrete_eval():
            c, ids, vals = PowerDiagram( x, weights = w, distribution = M_hess, kernel_dtype = "FP64" ).hessian_rows()
        rows, cols, v = [ ], [ ], [ ]
        for i in range( n ):
            k = c[ i ]
            ok = ids[ i, :k ] >= 0
            rows += [ i ] * int( ok.sum() ); cols += list( ids[ i, :k ][ ok ] ); v += list( -vals[ i, :k ][ ok ] )
            rows.append( i ); cols.append( i ); v.append( float( vals[ i, :k ][ ok ].sum() ) )
        return sp.csr_matrix( ( v, ( rows, cols ) ), shape = ( n, n ) )

    scale = None
    for it in range( max_iter ):
        m = meas( w )
        r = nu - m
        if numpy.abs( r ).max() <= tol * nu:
            return w, it, True
        J = jac( w )
        d = spl.spsolve( ( J + 1e-9 * sp.identity( n ) * J.diagonal().mean() ).tocsc(), r )
        if scale is None:                                                         # the units of `hessian_rows` against `measures`
            e = 1e-3 * numpy.abs( w ).max() / max( numpy.abs( d ).max(), 1e-300 ) if numpy.abs( w ).max() > 0 else 1e-6 / numpy.abs( d ).max()
            dm = ( meas( w + e * d ) - m ) / e
            scale = float( ( dm @ ( J @ d ) ) / ( ( J @ d ) @ ( J @ d ) ) )
            d = d / scale
        else:
            d = d / scale
        t, f0 = 1.0, numpy.abs( r ).max()
        while t > 1e-6:
            m2 = meas( w + t * d )
            if ( m2 > 0 ).all() and numpy.abs( nu - m2 ).max() < f0 * ( 1 - 1e-4 * t ):
                break
            t /= 2
        else:
            return w, it, False
        w = w + t * d
    return w, max_iter, False


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument( "--ns", default = "1000" )
    ap.add_argument( "--kinds", default = "uniform,clusters" )
    ap.add_argument( "--floors", default = "0,1e-2,0.1,0.3" )
    ap.add_argument( "--stages", type = int, default = 9 )
    ap.add_argument( "--step", type = float, default = 2.0 )
    ap.add_argument( "--predict", default = "none", help = "start of each stage: `none` ( the last weights ) or a polynomial through the last 3 stages in sigma, sigma2, logsigma, inv" )
    ap.add_argument( "--order", type = int, default = 2 )
    a = ap.parse_args()
    out = os.environ.get( "ERRAND_OUT_DIR" ) or sys.exit( "run with errand -o" )
    rows = [ ]

    def add( **row ):
        rows.append( row )
        ( Path( out ) / "rows.json" ).write_text( json.dumps( rows, indent = 1 ) )
        print( "  ".join( f"{ k }={ v :.4g}" if isinstance( v, float ) else f"{ k }={ v }" for k, v in row.items() ), flush = True )

    for kind in a.kinds.split( "," ):
        for n in ( int( float( v ) ) for v in a.ns.split( "," ) ):
            x, y = clouds( kind, n, numpy.random.default_rng( 0 ) )
            r = 1 << int( round( numpy.log2( numpy.sqrt( n ) ) ) )
            R = 2 * r
            w = None
            for d in ( image( y, max( r // 4, 2 ), 1.0 ), image( y, r, 1.0 ), image( y, r, 0.0 ), image( y, R, 0.0 ) ):
                w, st, t = run( x, d, w )
            w_pix = w
            P, cnt = pixel_points( y, R, int( numpy.bincount( numpy.minimum( ( y * R ).astype( int ), R - 1 ) @ [ R, 1 ] ).max() ) )
            _, _, _, T = exact_from( x, y, candidates( x, y, w, 32 ) )
            exact = cKDTree( y ).query( T )[ 1 ]
            for phi in ( float( v ) for v in a.floors.split( "," ) ):
                w = w_pix
                hist = [ ]
                for k in range( a.stages ):
                    s = ( 1 / R ) * a.step ** ( -k )
                    Mt, nl = mesh_confined( y, P, cnt, R, s, 1.0, 0.0, n )
                    Mh = mesh_confined( y, P, cnt, R, s, 1.0, phi, n )[ 0 ] if phi > 0 else Mt
                    t0 = time.time()
                    w_start = w
                    u = { "none": s, "sigma": s, "sigma2": s * s, "logsigma": numpy.log( s ), "inv": 1 / s }[ a.predict ]
                    if a.predict != "none" and len( hist ) > a.order:
                        us = numpy.array( [ h[ 0 ] for h in hist[ -( a.order + 1 ): ] ] )
                        ws = numpy.array( [ h[ 1 ] for h in hist[ -( a.order + 1 ): ] ] )
                        L = numpy.array( [ numpy.prod( [ ( u - us[m] ) / ( us[j] - us[m] ) for m in range( len( us ) ) if m != j ] ) for j in range( len( us ) ) ] )
                        w_start = L @ ws
                    w2, it, ok = newton( x, Mt, Mh, w_start, 1e-3 )
                    hist.append( ( u, w2 - w2.mean() ) )
                    near1 = candidates( x, y, w2, 1 ).reshape( -1 )
                    add( kind = kind, n = n, predict = a.predict, floor_matrix = phi, k = k, s_over_h = s * numpy.sqrt( n ), leaves = nl, iters = it, converged = ok, t = time.time() - t0,
                         hit = float( ( near1[ exact ] == numpy.arange( n ) ).mean() ) )
                    if not ok:
                        break
                    w = w2
