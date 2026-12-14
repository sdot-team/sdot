"""NEWTON STEPS AGAINST MOTION: diracs placed at the barycentres of the transport to one frame of a moving scene, then
the transport to a frame `skip` frames later, from the Voronoi diagram ( zero weights ). The scene is the camera demo's
synthetic one ( `~/Projects/sdot-camera`, `camera.Synthetic` + noise ), copied here so that the bench stands alone.

Run with errand ( from `~/Projects` ):
    errand run -o -x -n motion -- micromamba run -n sdot-camera python sdot-ffi/bench/bench_motion.py [ n=19200 ] [ trace=1 ]
"""
import os, sys, time, json
os.environ[ "LOOM_FRAMEWORK" ] = "numpy"
import numpy as np, cv2, sdot

ARGS = dict( a.split( "=", 1 ) for a in sys.argv[ 1: ] )
OUT = os.environ.get( "ERRAND_OUT_DIR" ) or sys.exit( "run with errand" )


def frame( t, rng ):
    """the synthetic scene of `camera.Synthetic` at time `t`, with the noise of `bench_speed.Noisy`"""
    img = np.full( ( 480, 640, 3 ), 225, np.uint8 )
    cv2.circle( img, ( int( 320 + 180 * np.sin( t / 25 ) ), 240 ), 110, ( 30, 30, 30 ), -1 )
    cv2.rectangle( img, ( 60, 60 ), ( 190, 170 ), ( 120, 120, 120 ), -1 )
    cv2.putText( img, "sdot", ( 330, 440 ), cv2.FONT_HERSHEY_SIMPLEX, 4, ( 0, 0, 0 ), 14 )
    img = cv2.GaussianBlur( img, ( 0, 0 ), 2 ).astype( np.float32 )
    return np.clip( img + rng.normal( 0, 4, img.shape ), 0, 255 ).astype( np.uint8 )


def density_of( img, width, gamma = 1.6 ):
    """`camera.density_of`: darkness, contrast stretched, + 0.05; `[ ny, nx ]`, rows downwards"""
    gray = cv2.cvtColor( img, cv2.COLOR_BGR2GRAY )
    height = int( round( width * gray.shape[ 0 ] / gray.shape[ 1 ] ) )
    gray = cv2.resize( gray, ( width, height ), interpolation = cv2.INTER_AREA ).astype( np.float64 )
    lo, hi = np.percentile( gray[ ::4, ::4 ], [ 2, 98 ] )
    gray = 1 - np.clip( ( gray - lo ) / max( hi - lo, 30.0 ), 0, 1 )
    return gray ** gamma + 0.05


def image( d, degree = 0, blur = 0 ):
    """`[ ny, nx ]` rows downwards -> `Image` ( `[ nx, ny ]`, y upwards ); `degree = 1`: bilinear on each pixel, the
    value at a corner the mean of the 4 pixels around it ( Bernstein coefficients of degree 1 = the corner values )"""
    if blur:
        d = cv2.GaussianBlur( d, ( 0, 0 ), blur, borderType = cv2.BORDER_REFLECT )
    v = np.ascontiguousarray( d[ ::-1 ].T )
    if degree == 0:
        return sdot.Image( v, frame = [ 1.0, 0.75 ] )
    # ( `SplineGrid( v, degree = 1 )`, the P1 spline of the centres, half pixels at the ends: measured ~250 ms more per solve and
    #   more steps here -- the uniform grid below is the one measured in the page )
    e = np.pad( v, 1, mode = "edge" )
    c = 0.25 * ( e[ :-1, :-1 ] + e[ 1:, :-1 ] + e[ :-1, 1: ] + e[ 1:, 1: ] )        # the corners, `[ nx + 1, ny + 1 ]`
    co = np.stack( [ c[ :-1, :-1 ], c[ :-1, 1: ], c[ 1:, :-1 ], c[ 1:, 1: ] ], axis = -1 )   # ( a0, a1 ) -> 2 a0 + a1
    return sdot.Image( np.ascontiguousarray( co ), frame = [ 1.0, 0.75 ], degree = 1 )


def solve( positions, d, n, tuning = None, verbose = False, degree = 0, blur = 0, levels = 0, ratio = 4, d_old = None, motion = 0,
           floor = 0.05, smooth_first = 0, **kw ):
    d = d + floor - 0.05
    if d_old is not None: d_old = d_old + floor - 0.05
    t0 = time.perf_counter()
    s = dict( tol = 1 / n, continuation = "never", on_failure = "ignore" )
    nb = []
    if motion:
        s[ "weights0" ], nb = coarse_motion_start( positions, d_old, d, n, motion, verbose, degree, blur, tuning )
    if smooth_first:                               # a first solve on the bilinear image ( loose ), the exact one from its weights
        s1 = dict( s, tol = smooth_first / n )
        t1 = dict( residual = "lin" ); t1.update( tuning or {} )
        p1 = sdot.OtProblem( sdot.SumOfDiracs( positions ), image( d, 1, blur ) ).solve( sdot.Iterative( **s1, tuning = sdot.Tuning( **t1 ) ), verbose )
        s[ "weights0" ] = np.asarray( getattr( p1.weights, "value", p1.weights ) ).reshape( -1 )
        nb = [ int( p1.stats[ "nb_iter" ] ) ]
    if levels:
        s[ "weights0" ], nb = coarse_start( positions, d, n, levels, ratio, verbose, degree, blur, tuning )
    s.update( kw )
    t = dict( residual = "lin" )
    t.update( tuning or {} )
    plan = sdot.OtProblem( sdot.SumOfDiracs( positions ), image( d, degree, blur ) ).solve( sdot.Iterative( **s, tuning = sdot.Tuning( **t ) ), verbose )
    ms = 1000 * ( time.perf_counter() - t0 )
    plan.coarse_iters = nb
    return plan, ms


def coarse_motion_start( positions, d_old, d, n, ratio, verbose = False, degree = 0, blur = 0, tuning = None, coarse_tol = 0.1, h = 2.0 ):
    """MOTION START: a subset of the diracs ( `n / ratio` ) solved on the OLD density, then on the new one from there; the
    DIFFERENCE of their weights -- what the motion asks, smooth, the noise of the subset's own irregularity cancelled -- interpolated
    at every dirac. ( The diracs being barycentres for the old density, their own solution there is near the Voronoi )"""
    m = n // ratio
    sub = np.random.default_rng( 2 ).permutation( n )[ :m ]
    p = positions[ sub ]
    t = dict( residual = "lin" ); t.update( tuning or {} )
    ws, nb = [], []
    for dd in ( d_old, d ):
        s = dict( tol = coarse_tol / m, continuation = "never", on_failure = "ignore", max_iter = 40 )
        if ws: s[ "weights0" ] = ws[ -1 ]
        plan = sdot.OtProblem( sdot.SumOfDiracs( p ), image( dd, degree, blur ) ).solve( sdot.Iterative( **s, tuning = sdot.Tuning( **t ) ), verbose )
        ws.append( np.asarray( getattr( plan.weights, "value", plan.weights ) ).reshape( -1 ) )
        nb.append( int( plan.stats[ "nb_iter" ] ) )
    return smooth_at( p, ws[ 1 ] - ws[ 0 ], positions, h * ( 0.75 / m ) ** 0.5 ), nb


def smooth_at( p, v, q, h, k = 48 ):
    """the gaussian mean ( width `h` ) of the values `v` at the points `p`, at the points `q`"""
    from scipy.spatial import cKDTree
    dist, idx = cKDTree( p ).query( q, min( k, len( p ) ) )
    g = np.exp( -0.5 * ( dist / h ) ** 2 )
    g[ :, 0 ] += 1e-300
    return ( g * v[ idx ] ).sum( 1 ) / g.sum( 1 )


def coarse_start( positions, d, n, levels, ratio, verbose = False, degree = 0, blur = 0, tuning = None, coarse_tol = 0.1, **kw ):
    """MULTISCALE START: the transport of a subset of the diracs ( `n / ratio^l` ), its weights interpolated ( P1 on the
    coarse Delaunay, nearest outside ) at the next level's diracs, down to all of them. The subsets are nested ( a random
    order, the first `m` ), so that a coarse dirac is also a fine one"""
    from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
    order = np.random.default_rng( 2 ).permutation( n )
    sizes = [ n // ratio ** l for l in range( levels, 0, -1 ) ]
    w, prev, nb = None, None, []
    for m in sizes:
        p = positions[ order[ :m ] ]
        if w is not None:
            w = interp( prev, w, p )
        s = dict( tol = coarse_tol / m, continuation = "never", on_failure = "ignore", max_iter = 30 )
        if w is not None: s[ "weights0" ] = w
        t = dict( residual = "lin" ); t.update( tuning or {} )
        plan = sdot.OtProblem( sdot.SumOfDiracs( p ), image( d, degree, blur ) ).solve( sdot.Iterative( **s, tuning = sdot.Tuning( **t ) ), verbose )
        w = np.asarray( getattr( plan.weights, "value", plan.weights ) ).reshape( -1 )
        nb.append( int( plan.stats[ "nb_iter" ] ) )
        prev = p
    w_full = np.empty( n )
    w_full[ order ] = interp( prev, w, positions[ order ] )
    return w_full, nb


def interp( p, w, q ):
    from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
    r = LinearNDInterpolator( p, w )( q )
    bad = ~np.isfinite( r )
    if bad.any():
        r[ bad ] = NearestNDInterpolator( p, w )( q[ bad ] )
    return r


def barycenters( plan ):
    return np.asarray( getattr( plan.barycenters, "value", plan.barycenters ) )


def start_positions( n, d0 ):
    """the diracs after a few frames on `d0` ( lloyd steps on a fixed density: barycentres of a converged transport )"""
    rng = np.random.default_rng( 1 )
    p = np.c_[ rng.random( n ), 0.75 * rng.random( n ) ]
    for _ in range( 6 ):
        plan, _ = solve( p, d0, n, continuation = "auto" )
        p = barycenters( plan )
    return p


VARIANTS = {
    "ref"        : dict(),
    "log"        : dict( tuning = dict( residual = "log" ) ),
    "P1"         : dict( degree = 1 ),
    "blur 1"     : dict( blur = 1.0 ),
    "trials"     : dict( tuning = dict( step = "trials" ) ),
    "search"     : dict( tuning = dict( step = "search" ) ),
    "cont auto"  : dict( continuation = "auto" ),
    "chol"       : dict( tuning = dict( linear_solver = "cholesky" ) ),
    "chol blur"  : dict( blur = 1.0, tuning = dict( linear_solver = "cholesky" ) ),
    "blur power" : dict( blur = 1.0, tuning = dict( residual = "power" ) ),
    "blur log"   : dict( blur = 1.0, tuning = dict( residual = "log" ) ),
    "P1 then P0" : dict( smooth_first = 1.0 ),
    "P1 4 then P0": dict( smooth_first = 4.0 ),
    "P1 auto"    : dict( degree = 1, continuation = "auto" ),
    "blur auto"  : dict( blur = 1.0, continuation = "auto" ),
}


if __name__ == "__main__":
    n, width = int( ARGS.get( "n", 19200 ) ), int( ARGS.get( "width", 160 ) )
    trace = int( ARGS.get( "trace", 0 ) )
    skips = [ int( s ) for s in ARGS.get( "skips", "1,3,10,30" ).split( "," ) ]
    t0s = [ int( s ) for s in ARGS.get( "t0", "20,45" ).split( "," ) ]
    names = ARGS[ "variants" ].split( "," ) if "variants" in ARGS else list( VARIANTS )
    rng = np.random.default_rng( 0 )
    frames = { t: density_of( frame( t, rng ), width ) for t in range( min( t0s ), max( t0s ) + max( skips ) + 1 ) }
    p0s = { t0: start_positions( n, frames[ t0 ] ) for t0 in t0s }
    res = []
    for name in names:
        for skip in skips:
            for t0 in t0s:
                d0, d1 = frames[ t0 ], frames[ t0 + skip ]
                change = float( np.abs( d1 / d1.mean() - d0 / d0.mean() ).mean() )
                if trace:
                    print( f"===== { name } skip { skip } t0 { t0 }: relative L1 change { change :.3f}", flush = True )
                plan, ms = solve( p0s[ t0 ], d1, n, verbose = bool( trace ), d_old = d0, **VARIANTS[ name ] )
                st = dict( plan.stats )
                r = dict( variant = name, skip = skip, t0 = t0, change = change, ms = ms, newton = int( st[ "nb_iter" ] ),
                          status = str( st[ "status" ] ), nb_diag = int( st.get( "nb_diag", -1 ) ) )
                res.append( r )
                print( f"{ name :12s} skip { skip :3d} t0 { t0 :3d}  change { change :.3f}  { ms :7.1f} ms  newton { r[ 'newton' ] :3d}"
                       f"  diag { r[ 'nb_diag' ] :3d}  { r[ 'status' ] }  coarse { plan.coarse_iters }  start { st.get( 'start' ) }", flush = True )
    json.dump( res, open( os.path.join( OUT, "motion.json" ), "w" ), indent = 1 )
