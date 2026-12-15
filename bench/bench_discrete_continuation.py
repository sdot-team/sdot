"""PURE DISCRETE-DISCRETE with sdot's help: n diracs x to n points y ( equal masses ).

1. semi-discrete transport from x to an IMAGE of the y ( their histogram, smoothed by `s` pixels ), on finer and finer grids;
2. the weights w say in which cells each y_j falls: its candidates are the `k` diracs of smallest power distance
   |x_i - y_j|^2 - w_i ( a kNN in dimension d + 1 );
3. an exact solve on this sparse graph ( POT's network simplex ), completed by the pairs its duals call for until it is
   certified optimal; compared with candidates from plain nearest neighbours, and with an entropic solver ( GeomLoss )
   at several blurs, on the same clouds: cost and map errors against the certified optimum.

    errand run -o --env lmo-torch --gpus 1 --cpus 16 --ram 28G bench/bench_discrete_continuation.py
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy
from scipy.ndimage import gaussian_filter
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree

from sdot import Image, Iterative, OtProblem, SumOfDiracs, Tuning


def host( a ):
    return numpy.asarray( getattr( a, "value", a ) )


def clouds( kind, n, rng ):
    x = rng.random( ( n, 2 ) )
    if kind == "uniform":
        y = rng.random( ( n, 2 ) )
    else:                                   # two clusters and a thin ring: far from the source
        a = rng.normal( [ 0.3, 0.3 ], 0.07, ( n // 3, 2 ) )
        t = rng.random( n // 3 ) * 2 * numpy.pi
        b = [ 0.65, 0.65 ] + 0.25 * numpy.stack( [ numpy.cos( t ), numpy.sin( t ) ], 1 ) + rng.normal( 0, 0.005, ( n // 3, 2 ) )
        c = rng.normal( [ 0.75, 0.2 ], 0.05, ( n - 2 * ( n // 3 ), 2 ) )
        y = numpy.clip( numpy.concatenate( [ a, b, c ] ), 0, 1 )
    return x, y


def semi_discrete( x, y, levels ):
    """`levels`: [ ( pixels per side, smoothing in pixels ) ]; returns the weights of the last level"""
    w = None
    for res, s in levels:
        t = time.perf_counter()
        h = numpy.histogram2d( y[ :, 0 ], y[ :, 1 ], bins = res, range = [ [ 0, 1 ], [ 0, 1 ] ] )[ 0 ]
        h = gaussian_filter( h, s, mode = "nearest" ) + 1e-6 * h.mean()           # ( no empty region )
        # `Image( values )`: the first axis of `values` is x, as of histogram2d
        img = Image( values = h, origin = [ 0.0, 0.0 ], pixel_frame = numpy.eye( 2 ) / res )
        settings = Iterative( tol = 0.0, max_iter = 200, weights0 = w, on_failure = "ignore", tuning = Tuning( mass_rtol = 1e-2 ) )
        p = OtProblem( SumOfDiracs( x ), img ).solve( settings )
        w = host( p.weights ).reshape( -1 )
        print( f"    level { res }^2 s={ s }: { p.stats[ 'status' ] }, { p.stats[ 'nb_iter' ] } it, { time.perf_counter() - t :.2f} s", flush = True )
    return w


def candidates( x, y, w, k ):
    lift = numpy.sqrt( numpy.maximum( w.max() - w, 0 ) )
    tree = cKDTree( numpy.column_stack( [ x, lift ] ) )
    _, idx = tree.query( numpy.column_stack( [ y, numpy.zeros( len( y ) ) ] ), k = k )
    return idx                                                                   # [ j, k ] -> i


def exact_from( x, y, idx, max_rounds = 50 ):
    """the EXACT assignment from the candidates `idx` ( `[ j, k ]` -> i ): POT's network simplex on the sparse costs; its
    duals `( u, v )` then tell which left-out pairs have a negative reduced cost `|x_i - y_j|^2 - u_i - v_j` ( the same
    lifted kNN, weights u ): they are added and the problem solved again, until none is. Returns `( cost, rounds, edges, image of each x )`"""
    import ot
    n, k = idx.shape
    # a pairing along the first axis: the sparse problem is always feasible
    fi, fj = numpy.argsort( x[ :, 0 ] ), numpy.argsort( y[ :, 0 ] )
    keys = numpy.unique( numpy.concatenate( [ idx.reshape( -1 ) * n + numpy.repeat( numpy.arange( n ), k ), fi * n + fj ] ) )
    mass = numpy.full( n, 1.0 / n )
    for rounds in range( 1, max_rounds + 1 ):
        i, j = keys // n, keys % n
        M = coo_matrix( ( ( ( x[ i ] - y[ j ] ) ** 2 ).sum( 1 ), ( i, j ) ), shape = ( n, n ) )
        G, log = ot.emd( mass, mass, M, numItermax = 100_000_000, log = True )
        u, v = numpy.asarray( log[ "u" ] ), numpy.asarray( log[ "v" ] )
        near = candidates( x, y, u, 8 )
        jj = numpy.repeat( numpy.arange( n ), 8 )
        ii = near.reshape( -1 )
        red = ( ( x[ ii ] - y[ jj ] ) ** 2 ).sum( 1 ) - u[ ii ] - v[ jj ]
        # only pairs not already in the graph ( those have a reduced cost 0 up to round-off ), above the round-off level
        bad = ( red < -1e-9 * log[ "cost" ] ) & ~numpy.isin( ii * n + jj, keys )
        if not bad.any():
            return float( log[ "cost" ] ), rounds, len( keys ), numpy.asarray( G @ y ) * n
        print( f"      round { rounds }: { int( bad.sum() ) } pairs added, worst reduced cost { red[ bad ].min() / log[ 'cost' ] :.1e} x cost", flush = True )
        keys = numpy.union1d( keys, ii[ bad ] * n + jj[ bad ] )
    return float( log[ "cost" ] ), -max_rounds, len( keys ), None


def entropic( x, y, blur, scaling = 0.9 ):
    """GeomLoss on the card: `( W2^2, image of each x, seconds )`"""
    import torch
    from geomloss import SamplesLoss
    device = "cuda" if torch.cuda.is_available() else "cpu"
    X, Y = ( torch.tensor( a, device = device, dtype = torch.float32 ) for a in ( x, y ) )
    X.requires_grad_( True )
    t = time.perf_counter()
    loss = SamplesLoss( "sinkhorn", p = 2, blur = blur, scaling = scaling, backend = "multiscale" )
    v = loss( X, Y )
    g, = torch.autograd.grad( v, X )
    T = ( X - g * len( x ) ).detach().cpu().numpy()      # cost |x-y|^2 / 2
    res = 2 * float( v ), T, time.perf_counter() - t
    return res


if __name__ == "__main__":
    out = os.environ.get( "ERRAND_OUT_DIR" ) or sys.exit( "run with errand -o" )
    rng = numpy.random.default_rng( 0 )
    rows = [ ]

    def add( **row ):
        rows.append( row )
        ( Path( out ) / "rows.json" ).write_text( json.dumps( rows, indent = 1 ) )
        print( "  ".join( f"{ k }={ v :.4g}" if isinstance( v, float ) else f"{ k }={ v }" for k, v in row.items() ), flush = True )

    # compilations, out of the timings
    x, y = clouds( "uniform", 1000, numpy.random.default_rng( 1 ) )
    semi_discrete( x, y, [ ( 16, 1.0 ), ( 32, 1.0 ) ] )
    entropic( x, y, 0.01 )

    for kind, n in [ ( "uniform", 1000 ), ( "uniform", 10_000 ), ( "uniform", 100_000 ), ( "clusters", 1000 ), ( "clusters", 10_000 ) ]:
        x, y = clouds( kind, n, rng )
        h = n ** -0.5
        r = int( numpy.sqrt( n ) )
        t = time.perf_counter()
        w = semi_discrete( x, y, [ ( r // 4, 1.0 ), ( r, 1.0 ), ( 2 * r, 1.0 ) ] )
        t_sd = time.perf_counter() - t

        cost, rounds, edges, T_exact = exact_from( x, y, candidates( x, y, w, 32 ) )
        assert rounds > 0
        add( kind = kind, n = n, method = "sdot+simplex", t = time.perf_counter() - t, t_sdot = t_sd, err_cost = 0.0, err_map = 0.0, rounds = rounds )

        for blur in ( 0.01, 0.003, 0.001 ):
            c, T, dt = entropic( x, y, blur )
            add( kind = kind, n = n, method = "geomloss", blur = blur, t = dt, err_cost = abs( c / cost - 1 ),
                 err_map = float( numpy.sqrt( ( ( T - T_exact ) ** 2 ).sum( 1 ).mean() ) / h ) )

        if n <= 10_000:
            t = time.perf_counter()
            c, rounds, edges, _ = exact_from( x, y, candidates( x, y, numpy.zeros( n ), 32 ) )
            add( kind = kind, n = n, method = "neighbours+simplex", t = time.perf_counter() - t, rounds = rounds )
