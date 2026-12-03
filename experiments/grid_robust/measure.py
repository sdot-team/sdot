"""THE ROBUSTNESS OF THE DEDICATED 2D GRID SOLVERS ( `grid/GridSteps.h`, 2026-11-30, not committed ): the cases of
`experiments/grid_fail`, `experiments/grid_contrast`, `bench/bench_grid.py` and warm starts, with `robust` = the bits of
`grid/GridSteps.h::Robust` ( 0: the solvers as of 2026-11-29, 111: the default ) and `step` ( `grid/GridSteps.h::GridStep`:
auto, trials, limits, search, optimal; 2026-12-01 ). One row per case: status, steps, diagrams, backtracks, time.

    errand run -x --env lmo-jax 'sdot-ffi/experiments/grid_robust/measure.py::cases' --grid=, --robust=0,111 --device=cpu
    errand run --env lmo-jax --gpus 1 'sdot-ffi/experiments/grid_robust/measure.py::cases' --grid=, --robust=0,111 --device=default
"""
import errand
import os
import sys

HERE = os.path.dirname( os.path.abspath( __file__ ) )


def image_values( name, P = 1024, floor = 1e-3 ):
    import numpy as np
    t = ( np.arange( P ) + 0.5 ) / P
    x, y = np.meshgrid( t, t, indexing = "ij" )
    if name == "bands":
        th = np.deg2rad( 30 )
        v = ( np.sin( 2 * np.pi * ( x * np.cos( th ) + y * np.sin( th ) ) / 0.25 ) > 0 ).astype( float )
    elif name == "sine":
        v = ( 0.5 + 0.5 * np.sin( 6 * np.pi * x ) * np.sin( 4 * np.pi * y ) ) ** 4
    elif name == "star":
        from matplotlib.path import Path
        k = np.arange( 10 )
        r = np.where( k % 2 == 0, 0.42, 0.17 )
        a = np.pi / 2 + k * np.pi / 5
        poly = np.stack( [ 0.5 + r * np.cos( a ), 0.5 + r * np.sin( a ) ], axis = 1 )
        v = Path( poly ).contains_points( np.stack( [ x.ravel(), y.ravel() ], axis = 1 ) ).reshape( P, P ).astype( float )
    elif name == "sines":                                # ( bench_grid's field, at the pixel centres )
        v = 1 + 0.5 * np.sin( 6 * np.pi * x ) * np.sin( 4 * np.pi * y )
    v = v / v.max()
    return np.maximum( v, floor )


def p1_values( name, P = 512, floor = 1e-3 ):
    """the Bernstein coefficients `[ P, P, 4 ]` of a bilinear image ( its nodes' values )"""
    import numpy as np
    nodes = image_values( name, P + 1, floor )
    return np.stack( [ nodes[ :-1, :-1 ], nodes[ :-1, 1: ], nodes[ 1:, :-1 ], nodes[ 1:, 1: ] ], axis = -1 )


def gaussians( k, sigma ):
    import numpy as np
    rng = np.random.default_rng( 3 )
    c = 0.2 + 0.6 * rng.random( ( k, 2 ) )
    return c, np.full( k, sigma ), np.full( k, 1.0 / k )


CASES = {
    # name: ( target, N, warm )
    "fail_bands_32": ( "img0:bands", 32, None ), "fail_bands_64": ( "img0:bands", 64, None ),
    "fail_star_32": ( "img0:star", 32, None ), "fail_star_64": ( "img0:star", 64, None ),
    "fail_sine_32": ( "img0:sine", 32, None ), "fail_sine_64": ( "img0:sine", 64, None ),
    "contrast_bands_128": ( "img0:bands", 128, None ), "contrast_bands_256": ( "img0:bands", 256, None ),
    "contrast_star_128": ( "img0:star", 128, None ), "contrast_star_256": ( "img0:star", 256, None ),
    "contrast_sine_128": ( "img0:sine", 128, None ), "contrast_sine_256": ( "img0:sine", 256, None ),
    "docs_p1_sines_256": ( "img1:sines", 256, None ), "docs_p1_sines_512": ( "img1:sines", 512, None ),
    "docs_p1_sines_1024": ( "img1:sines", 1024, None ),
    "unit_512": ( "unit", 512, None ), "sines0_512": ( "img0:sines", 512, None ),
    "gauss1_sharp_512": ( "gauss:1:0.05", 512, None ), "gauss12_sharp_256": ( "gauss:12:0.04", 256, None ),
    "p1_star_128": ( "img1:star", 128, None ), "p1_bands_128": ( "img1:bands", 128, None ),
    "warm_good_star_128": ( "img0:star", 128, "good" ), "warm_bad_star_128": ( "img0:star", 128, "bad" ),
    "warm_good_sine_256": ( "img0:sine", 256, "good" ), "warm_bad_bands_128": ( "img0:bands", 128, "bad" ),
    # 3D ( `grid/GridNewton3D.h`, the uniform density on the box ): the masses of the diracs a gaussian bump over a floor
    "g3_soft_32": ( "box3:0.3:0.08", 32, None ), "g3_sharp_32": ( "box3:0.01:0.02", 32, None ), "g3_sharp_64": ( "box3:0.01:0.02", 64, None ),
}


def masses3( spec, N ):
    import numpy as np
    _, floor, s2 = spec.split( ":" )
    t = ( np.arange( N ) + 0.5 ) / N
    X, Y, Z = np.meshgrid( t, t, t, indexing = "ij" )
    m = ( np.exp( -( ( X - 0.35 ) ** 2 + ( Y - 0.6 ) ** 2 + ( Z - 0.5 ) ** 2 ) / float( s2 ) ) + float( floor ) ).ravel()
    return m / m.sum()


def target_of( spec ):
    import numpy as np
    import sdot
    kind, *rest = spec.split( ":" )
    if kind == "unit":
        return sdot.Image( np.ones( ( 4, 4 ) ) )
    if kind == "img0":
        return sdot.Image( image_values( rest[ 0 ], 1024 ) )
    if kind == "img1":
        return sdot.Image( values = p1_values( rest[ 0 ] ), degree = 1 )
    if kind == "gauss":
        c, s, m = gaussians( int( rest[ 0 ] ), float( rest[ 1 ] ) )
        return sdot.SumOfGaussians( c, s, m, support_box = ( np.zeros( 2 ), np.ones( 2 ) ) )
    raise ValueError( spec )


def run_case( name, device, step = "auto" ):
    import time
    import numpy as np
    import sdot
    spec, N, warm = CASES[ name ]
    kw = dict( on_failure = "ignore", tuning = sdot.Tuning( step = step ) )
    if spec.startswith( "box3" ):
        from sdot.distributions.Box import Box
        src, tgt = sdot.SumOfDiracsOnAGrid( ( N, N, N ), weights = masses3( spec, N ) ), Box( [ 0.0 ] * 3, [ 1.0 ] * 3 )
        sdot.ot_solve( sdot.SumOfDiracsOnAGrid( ( 8, 8, 8 ) ), tgt, **kw )   # ( the compilation )
        t = time.perf_counter()
        sol = sdot.ot_solve( src, tgt, **kw )
        wall = time.perf_counter() - t
        s = sol.stats
        return dict( case = name, step = step, status = s[ "status" ], it = int( s[ "nb_iter" ] ), diag = int( s[ "nb_diag" ] ), bt = int( s[ "nb_backtracks" ] ),
                     residual = float( s[ "residual" ] ), wall = wall, solver = s.get( "grid_solver", "?" ), fallback = "" )
    tgt = target_of( spec )
    src = sdot.SumOfDiracsOnAGrid( ( N, N ) )
    if warm is not None:
        # a good warm start: the solution for masses moved by 2 %; a bad one: the solution of another image ( the sine )
        if warm == "good":
            rng = np.random.default_rng( 1 )
            m = 1 + 0.02 * rng.standard_normal( N * N )
            prev = sdot.ot_solve( sdot.SumOfDiracsOnAGrid( ( N, N ), weights = m / m.sum() ), tgt, on_failure = "ignore" )
        else:
            other = "img0:sine" if "sine" not in spec else "img0:bands"
            prev = sdot.ot_solve( src, target_of( other ), on_failure = "ignore" )
        kw[ "weights0" ] = np.asarray( prev.weights )
    sdot.ot_solve( sdot.SumOfDiracsOnAGrid( ( 32, 32 ) ), tgt, on_failure = "ignore", tuning = sdot.Tuning( step = step ) )   # ( the compilation )
    t = time.perf_counter()
    sol = sdot.ot_solve( src, tgt, **kw )
    wall = time.perf_counter() - t
    s = sol.stats
    return dict( case = name, step = step, status = s[ "status" ], it = int( s[ "nb_iter" ] ), diag = int( s[ "nb_diag" ] ), bt = int( s[ "nb_backtracks" ] ),
                 residual = float( s[ "residual" ] ), wall = wall, solver = s.get( "grid_solver", "?" ), fallback = s.get( "grid_fallback", "" ) )


if p := errand.experiment( "cases", robust = errand.Param( 111 ), device = errand.Param( "cpu" ), only = errand.Param( "" ), threads = errand.Param( 0 ),
                              trace = errand.Param( 0 ), step = errand.Param( "auto" ) ):
    os.environ[ "SDOT_GRID_ROBUST" ] = str( p.robust )
    if p.trace:
        os.environ[ "SDOT_SOLVE_TRACE" ] = str( p.trace )
    if p.device == "cpu":
        os.environ[ "LOOM_DEVICE" ] = "cpu"
    if p.threads:
        os.environ[ "OMP_NUM_THREADS" ] = str( p.threads )
    import json
    names = [ n for n in CASES if not p.only or any( n.startswith( o ) for o in p.only.split( "+" ) ) ]
    rows = []
    for k, n in enumerate( names ):
        try:
            r = run_case( n, p.device, p.step )
        except Exception as e:                           # ( a case that raises: said, the others go on )
            r = dict( case = n, status = f"error: { type( e ).__name__ }: { str( e )[ :200 ] }" )
        rows.append( r )
        print( json.dumps( r ), flush = True )
        errand.step( n, done = ( k + 1 ) / len( names ) )
    ( p.out_dir / "rows.json" ).write_text( json.dumps( rows, indent = 1 ) )
    p.results[ "converged" ] = sum( r.get( "status" ) == "converged" for r in rows )
    p.results[ "diagrams" ] = sum( r.get( "diag", 0 ) for r in rows )
