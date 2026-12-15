"""SEMI-DISCRETE ( sdot ) AGAINST DISCRETE-DISCRETE ( geomloss + KeOps, POT ): time, memory, and how far the results are.

    errand run -o --env lmo-torch --gpus 1 --cpus 8 --ram 24G sdot-ffi/bench/bench_discrete.py --ns=1000,10000 --methods=sdot,geomloss

THE PROBLEM. `n` diracs of equal masses, uniform in the unit cube, towards the uniform density on the PENTAGON ( the unit
square with a corner cut: `x + y <= 1.6`; in dimension d, the cube cut by `sum x <= 0.8 d` ). sdot takes the density as
it is. A discrete-discrete solver needs points: the pentagon is replaced by `m = m_ratio * n` points of equal masses placed
by optimal quantization ( Lloyd, `sdot.quantization` ), computed once and kept ( `errand.memo` ).

THE TWO DO NOT SOLVE THE SAME PROBLEM. The discrete plan is another object ( entropic for geomloss, a permutation-like
plan towards the m points for the network simplex ), and the semi-discrete one is not a step towards it. What can be
compared is the value and the map of each dirac, against the semi-discrete solution at a tight tolerance:
  `err_w2`    | W2^2 - reference | / reference
  `err_map`   rms_i | T( x_i ) - b_i | / h, T the image of dirac i ( barycentric projection of the plan ), b_i the barycenter
              of its cell, h = n^-1/d the spacing of the diracs
The error due to the points alone ( before any solver ) is bounded by `quant_w2` = W2( m points, pentagon ): reported.

Each case runs IN A PROCESS OF ITS OWN ( memory peaks, and an out-of-memory kills its case only ); a warm-up on a small
problem first ( compilations ), then the best wall time of `reps`. Memory: the peak resident size of the process over what it
held after the warm-up, and on the card the peak of the whole process as `nvidia-smi` sees it ( KeOps and loom allocate
outside torch's allocator ).
"""

import argparse
import gc
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import errand
import numpy


def pentagon( d ):
    """`( directions, offsets )` of the unit cube cut by `sum x <= 0.8 d`"""
    A = numpy.concatenate( [ -numpy.eye( d ), numpy.eye( d ), numpy.ones( ( 1, d ) ) ] )
    b = numpy.concatenate( [ numpy.zeros( d ), numpy.ones( d ), [ 0.8 * d ] ] )
    return A, b


def diracs( n, d, seed ):
    return numpy.random.default_rng( seed ).random( ( n, d ) )


def host( a ):
    a = getattr( a, "value", a )
    if hasattr( a, "detach" ):
        a = a.detach().cpu()
    return numpy.asarray( a )


def sdot_solve( x, rtol ):
    from sdot import Iterative, OtProblem, Polytope, SumOfDiracs, Tuning
    A, b = pentagon( x.shape[ 1 ] )
    return OtProblem( SumOfDiracs( x ), Polytope( A, b ) ).solve( Iterative( tol = 0.0, max_iter = 200, tuning = Tuning( mass_rtol = rtol ) ) )


def lattice_targets( m ):
    """about `m` points of equal masses on the centres of a square lattice cut by the pentagon ( 2D ): a close to optimal
    quantization ( W2 of about 0.41 h, against 0.38 h for the hexagonal one ), made in no time for the sizes where Lloyd's is not"""
    step = numpy.sqrt( 0.92 / m )
    g = ( numpy.arange( int( numpy.ceil( 1 / step ) ) ) + 0.5 ) * step
    x, y = numpy.meshgrid( g, g, indexing = "ij" )
    p = numpy.stack( [ x.reshape( -1 ), y.reshape( -1 ) ], 1 )
    return p[ ( p[ :, 0 ] < 1 ) & ( p[ :, 1 ] < 1 ) & ( p.sum( axis = 1 ) <= 1.6 ) ]


@errand.memo( version = 1 )
def quantize( m, d, seed, max_iter ):
    """`m` points of equal masses quantizing the pentagon ( Lloyd ), and W2 between them and the density"""
    import sdot
    from sdot import Polytope
    A, b = pentagon( d )
    rng = numpy.random.default_rng( seed + 1000 )
    y = numpy.empty( ( 0, d ) )
    while len( y ) < m:
        z = rng.random( ( 2 * m, d ) )
        y = numpy.concatenate( [ y, z[ z.sum( axis = 1 ) <= 0.8 * d ] ] )[ :m ]
    import torch                              # ( a tensor: given numpy, `quantization` mixes it with its card results )
    y = torch.tensor( y, device = "cuda" if torch.cuda.is_available() and d <= 3 else "cpu" )
    y = host( sdot.quantization( Polytope( A, b ), y, max_iter = max_iter, ot_tol = 1e-2 / m, verbose = False ) )
    return { "points": y, "w2": float( numpy.sqrt( float( sdot_solve( y, 1e-4 ).cost ) ) ) }


@errand.memo( version = 1 )
def reference( n, d, seed ):
    """the semi-discrete solution at a tight tolerance: `W2^2` and the barycenters"""
    p = sdot_solve( diracs( n, d, seed ), 1e-6 )
    return { "w2sq": float( p.cost ), "barycenters": host( p.barycenters ) }


class GpuPeak:
    """the peak memory of THIS process on the card, as `nvidia-smi` sees it, sampled in the background"""

    def __init__( self ):
        self.peak, self.stop = 0, threading.Event()
        self.thread = threading.Thread( target = self._run, daemon = True )
        self.thread.start()

    def sample( self ):
        try:
            out = subprocess.run( [ "nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits" ],
                                  capture_output = True, text = True, timeout = 10 ).stdout
        except Exception:
            return
        for line in out.splitlines():
            pid, _, mem = line.partition( "," )
            if pid.strip() == str( os.getpid() ):
                self.peak = max( self.peak, int( mem ) )

    def _run( self ):
        while not self.stop.wait( 0.05 ):
            self.sample()

    def read( self ):
        self.sample()
        return self.peak / 1024        # GiB


def peak_rss():
    import resource
    r = resource.getrusage( resource.RUSAGE_SELF ).ru_maxrss
    return r / ( 1 << 30 if sys.platform == "darwin" else 1 << 20 )


def one_case( c ):
    """one method on one problem, in this process. `c`: the dict of the case"""
    method, n, d, m, dev = c[ "method" ], c[ "n" ], c[ "d" ], c[ "m" ], c[ "device" ]
    if d > 3:                                  # the card solves in 2D and 3D: sdot on the CPU ( geomloss stays on the card )
        os.environ[ "LOOM_DEVICE" ] = "cpu"
    # the reference is an sdot solve: beyond 3D it runs on the CPU and may not finish ( `--no-ref`: times and memory only )
    ref = None if c.get( "no_ref" ) else reference( n, d, c[ "seed" ] )
    if method != "sdot" and c.get( "no_ref" ):      # the Lloyd quantization is an sdot computation too: random points here
        z = numpy.random.default_rng( c[ "seed" ] + 1 ).random( ( 4 * m * d, d ) )
        y = { "points": z[ z.sum( axis = 1 ) <= 0.8 * d ][ :m ], "w2": None }
        assert len( y[ "points" ] ) == m
    elif method != "sdot" and c.get( "lattice" ):
        y = { "points": lattice_targets( m ), "w2": None }
        m = len( y[ "points" ] )
    else:
        y = quantize( m, d, c[ "seed" ], c[ "lloyd" ] ) if method != "sdot" else None
    x = diracs( n, d, c[ "seed" ] )
    x_small = x[ :min( n, 1000 ) ]

    solver_stats = { }
    if method == "sdot":
        def run( x_, _ ):
            p = sdot_solve( x_, c[ "rtol" ] )
            cost, bar = float( p.cost ), host( p.barycenters )
            solver_stats.update( { k: ( v if isinstance( v, str ) else float( v ) ) for k, v in p.stats.items() if k.startswith( "t_" ) or k.startswith( "nb_" ) or k in ( "status", "start" ) } )
            return cost, bar
    else:
        import torch
        if c[ "threads" ]:
            torch.set_num_threads( c[ "threads" ] )
        device = "cuda" if dev == "gpu" else "cpu"
        dtype = torch.float64 if method == "emd" or c[ "dtype" ] == "float64" else torch.float32
        tensor = lambda a: torch.tensor( a, dtype = dtype, device = device )

        def sync():
            if device == "cuda":
                torch.cuda.synchronize()

        if method == "geomloss":
            from geomloss import SamplesLoss
            backend = c[ "backend" ] if c[ "backend" ] != "auto" else ( "tensorized" if n * m <= 4e6 else "multiscale" if d <= 3 else "online" )
            def run( x_, y_ ):
                X, Y = tensor( x_ ), tensor( y_ )
                X.requires_grad_( True )
                loss = SamplesLoss( "sinkhorn", p = 2, blur = c[ "blur" ], scaling = c[ "scaling" ], backend = backend )
                v = loss( X, Y )
                g, = torch.autograd.grad( v, X )
                T = X - g * len( x_ )              # cost |x-y|^2 / 2: dv / dx_i = a_i ( x_i - T( x_i ) )
                sync()
                return 2 * float( v ), host( T )
        else:
            import ot
            def run( x_, y_ ):
                X, Y = tensor( x_ ), tensor( y_ )
                a, b = ot.unif( len( x_ ), type_as = X ), ot.unif( len( y_ ), type_as = Y )
                M = ot.dist( X, Y )                # |x-y|^2
                if method == "emd":
                    P = ot.emd( a, b, M, numItermax = 10_000_000 )
                else:                              # the entropic plan, in logs: reg = 2 blur^2 ( geomloss's blur, for |x-y|^2 )
                    P = ot.sinkhorn( a, b, M, 2 * c[ "blur" ] ** 2, method = "sinkhorn_log", numItermax = 10_000, stopThr = 1e-6 )
                cost = float( ( P * M ).sum() )
                T = ( P @ Y ) / P.sum( dim = 1, keepdim = True )
                sync()
                return cost, host( T )

    # warm-up: compilations
    ys = None if y is None else y[ "points" ][ :max( 1, len( x_small ) * m // n ) ]
    run( x_small, ys )

    base_rss = peak_rss()
    gpu = GpuPeak() if dev == "gpu" else None
    best, out = None, None
    for _ in range( c[ "reps" ] ):
        gc.collect()        # ( a dropped SdotPlan is in a reference cycle: its card memory waits for the collector )
        t = time.perf_counter()
        out = run( x, None if y is None else y[ "points" ] )
        w = time.perf_counter() - t
        best = w if best is None else min( best, w )
        if w > 600:
            break
    cost, T = out
    h = n ** ( -1 / d )
    return dict( c, t = best, rss_gb = peak_rss(), rss_delta_gb = peak_rss() - base_rss,
                 gpu_gb = gpu.read() if gpu else None, w2sq = cost, w2sq_ref = ref and ref[ "w2sq" ],
                 err_w2 = ref and abs( cost - ref[ "w2sq" ] ) / ref[ "w2sq" ],
                 err_map = ref and float( numpy.sqrt( ( ( T - ref[ "barycenters" ] ) ** 2 ).sum( axis = 1 ).mean() ) / h ),
                 quant_w2 = None if y is None else y[ "w2" ], solver_stats = solver_stats )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument( "--case", default = None, help = "( internal ) one case, as json: run it here and print its row" )
    ap.add_argument( "--ns", default = "1000,10000,100000" )
    ap.add_argument( "--dims", default = "2" )
    ap.add_argument( "--methods", default = "sdot,geomloss,emd,sinkhorn" )
    ap.add_argument( "--devices", default = "gpu" )
    ap.add_argument( "--m-ratios", default = "1,4" )
    ap.add_argument( "--blurs", default = "0.01,0.003,0.001" )
    ap.add_argument( "--sinkhorn-blurs", default = "0.01,0.003", help = "of POT's sinkhorn ( below, it does not converge in 10000 iterations )" )
    ap.add_argument( "--m-max", type = float, default = 1.2e6, help = "most points for the pentagon" )
    ap.add_argument( "--rtol", type = float, default = 1e-3, help = "sdot: stop on max|mass - target| / target" )
    ap.add_argument( "--scalings", default = "0.5,0.9,0.99", help = "of geomloss's annealing ( its default, 0.5, is the fast one )" )
    ap.add_argument( "--backend", default = "auto" )
    ap.add_argument( "--dtype", default = "float32", help = "of geomloss and sinkhorn ( emd: float64 )" )
    ap.add_argument( "--threads", type = int, default = 0 )
    ap.add_argument( "--reps", type = int, default = 3 )
    ap.add_argument( "--seed", type = int, default = 0 )
    ap.add_argument( "--lloyd", type = int, default = 100, help = "Lloyd iterations at most, for the points of the pentagon" )
    ap.add_argument( "--lattice", action = "store_true", help = "targets of geomloss / POT on a lattice cut by the pentagon ( no Lloyd ): for large n; 2D" )
    ap.add_argument( "--no-ref", action = "store_true", help = "for high dimensions: times and memory only ( no sdot reference, random target points ), not for sdot" )
    ap.add_argument( "--timeout", type = float, default = 900, help = "seconds, per case" )
    ap.add_argument( "--emd-max", type = float, default = 1.5e8, help = "largest n * m for emd" )
    ap.add_argument( "--sinkhorn-max", type = float, default = 1.5e8, help = "largest n * m for POT's sinkhorn" )
    ap.add_argument( "--geomloss-online-max", type = float, default = 1.1e10, help = "largest n * m for geomloss beyond 3D ( quadratic )" )
    a = ap.parse_args()

    if a.case:
        print( "ROW " + json.dumps( one_case( json.loads( a.case ) ) ) )
        return

    out_dir = os.environ.get( "ERRAND_OUT_DIR" ) or sys.exit( "run with errand -o" )
    ints = lambda s: [ int( float( v ) ) for v in s.split( "," ) ]
    cases = [ ]
    for dev in a.devices.split( "," ):
        for d in ints( a.dims ):
            for n in ints( a.ns ):
                for method in a.methods.split( "," ):
                    if method == "sdot" and dev == "gpu" and d > 3:
                        continue
                    ratios = [ 1 ] if method == "sdot" else ints( a.m_ratios )
                    for r in ratios:
                        m = n * r
                        if method != "sdot" and m > a.m_max:
                            continue
                        if ( method == "emd" and n * m > a.emd_max ) or ( method == "sinkhorn" and n * m > a.sinkhorn_max ):
                            continue
                        if method == "geomloss" and d > 3 and n * m > a.geomloss_online_max:
                            continue
                        scalings = [ float( v ) for v in a.scalings.split( "," ) ] if method == "geomloss" else [ None ]
                        for blur, scaling in [ ( b_, s_ ) for b_ in ( [ float( v ) for v in ( a.blurs if method == "geomloss" else a.sinkhorn_blurs ).split( "," ) ] if method in ( "geomloss", "sinkhorn" ) else [ None ] ) for s_ in scalings ]:
                            cases.append( dict( method = method, n = n, d = d, m = n if method == "sdot" else m, device = dev, blur = blur,
                                                rtol = a.rtol, scaling = scaling, backend = a.backend, dtype = a.dtype, threads = a.threads,
                                                reps = a.reps, seed = a.seed, lloyd = a.lloyd, no_ref = a.no_ref, lattice = a.lattice ) )

    rows_path = Path( out_dir ) / "rows.json"
    rows = [ ]
    for i, c in enumerate( cases ):
        name = f"{ c[ 'method' ] } { c[ 'device' ] } d={ c[ 'd' ] } n={ c[ 'n' ] } m={ c[ 'm' ] } blur={ c[ 'blur' ] } s={ c[ 'scaling' ] }"
        errand.step( name, done = i / len( cases ) )
        env = dict( os.environ )
        if c[ "device" ] == "cpu":
            env.update( CUDA_VISIBLE_DEVICES = "", LOOM_DEVICE = "cpu" )
        try:
            p = subprocess.run( [ sys.executable, __file__, "--case", json.dumps( c ) ], env = env, capture_output = True, text = True,
                                timeout = a.timeout )
            line = next( ( l for l in p.stdout.splitlines() if l.startswith( "ROW " ) ), None )
            row = json.loads( line[ 4: ] ) if line else dict( c, fail = ( p.stderr.strip().splitlines() or [ f"exit { p.returncode }" ] )[ -1 ][ :300 ] )
            if not line:
                print( p.stderr[ -3000: ], file = sys.stderr )
        except subprocess.TimeoutExpired:
            row = dict( c, fail = f"timeout { a.timeout } s" )
        rows.append( row )
        rows_path.write_text( json.dumps( rows, indent = 1 ) )
        g = lambda k, f: "-" if row.get( k ) is None else format( row[ k ], f )
        print( f"{ name :60s} " + ( f"FAIL { row[ 'fail' ] }" if "fail" in row else
               f"t={ g( 't', '.4g' ) } s  rss+={ g( 'rss_delta_gb', '.2f' ) } GB  gpu={ g( 'gpu_gb', '.2f' ) } GB  err_w2={ g( 'err_w2', '.2e' ) }  "
               f"err_map={ g( 'err_map', '.3f' ) }  quant_w2={ g( 'quant_w2', '.2e' ) }" ), flush = True )


if __name__ == "__main__":
    main()
