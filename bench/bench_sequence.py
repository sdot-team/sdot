"""PREPARED ONCE, MANY DIAGRAMS: the cost of `K` power diagrams on the same positions with weights that change at each
one -- what a Newton solve asks for. The weights are those of the steps of a real solve ( the case's seeds to equal masses on the
unit box, from Voronoi, `Iterative( keep_weights = True )` ): they move from one diagram to the next as a solve moves them.

    errand run --env lmo-numpy 'sdot-ffi/bench/bench_sequence.py::*' --case=uniform --dim=2 --threads=8 --method=rings,walk

`--method`:
  rings   the solver's way ( `PowerDiagram_Bsp._measures_sequence`, `sdotplan/Sweep.h` ): the first diagram by the walk in the
          tree, each next one from the previous diagram's graph ( `Rings2D.h`, `Rings3D.h`, the zones prove it ). Masses only.
  calls   the same from Python: a `PowerDiagram` whose weights are set again before each `measures`, the previous graph
          carried from call to call in its neighbour memory ( `_measures_by_sweep`; `memory`: 32 when the default is 0 ).
  walk    the same calls, by the per-cell kernel ( `use_sweep = False` ): the walk in the tree each time, with the neighbour
          memory of the previous call ( `memory`, the default of the dimension ).
Timed: the preparation ( tree + diagram ), the first diagram, the mean of the next ones; the minimum over `reps` runs, each
from scratch. `--dump=FILE` writes the cloud with the final weights in the format of `cases/`.
"""

from errand import Param, bench, require


CASE_CHOICES = [ "uniform", "lines_voronoi", "lines_equal", "planes_voronoi", "planes_equal" ]

if p := bench( "sequence",
               case      = Param( "uniform", choices = CASE_CHOICES, help = "the case ( see cases.py ); `uniform` uses --dim" ),
               dim       = Param( 2, help = "dimension of the `uniform` case" ),
               n         = Param( 0, help = "number of seeds ( 0: 1e6 for the uniform ones, the file's size otherwise )" ),
               method    = Param( "rings", choices = [ "rings", "calls", "walk" ], help = "how the next diagrams are made ( see the docstring )" ),
               threads   = Param( 0, help = "workers ( 0: all the cores, -1: the physical ones )" ),
               pin       = Param( "yes", choices = [ "yes", "no", "env" ], help = "pin worker w to core w" ),
               kernel    = Param( "double", choices = [ "double", "float" ], help = "the kernel float type" ),
               memory    = Param( -1, help = "neighbour memories per seed ( -1: the default of the dimension, 0: none )" ),
               reps      = Param( 3, help = "runs from scratch, we keep the fastest" ),
               seed      = Param( 0, help = "seed of the uniform draw" ),
               device    = Param( "auto", choices = [ "auto", "cpu" ], help = "`cpu`: the CPU even where there is a card ( `LOOM_DEVICE=cpu`, `JAX_PLATFORMS=cpu` ); `auto`: loom's choice" ),
               kernels   = Param( "catalogue", choices = [ "catalogue", "compile" ], help = "`catalogue`: what loom serves; `compile`: compiled for this machine ( `LOOM_KERNELS=compile` )" ),
               dump      = Param( "", help = "write the cloud with the final weights to this file ( the `cases/` format )" ) ):
    require( exclusive = True )      # a timing: the machine to itself ( ADR 0014 )
    import numpy
    import benchlib
    import cases
    benchlib.set_device( p.device )                # BEFORE importing loom: the device is decided once
    benchlib.set_kernels( p.kernels )                 # BEFORE importing loom
    benchlib.set_threads( p.threads, p.pin )
    from sdot import AaBsp, PowerDiagram, box_half_spaces
    import time

    name = f"uniform{ p.dim }d" if p.case == "uniform" else p.case
    pos, _, d = cases.case( name, n = p.n or None, seed = p.seed )
    n = len( pos )
    kernel = "FP64" if p.kernel == "double" else "FP32"
    memory = None if p.memory < 0 else p.memory
    box = box_half_spaces( [ 0 ] * d, [ 1 ] * d )
    print( "  " + benchlib.env_report() + "; " + benchlib.driver_line() )

    # the weights of a real solve, step by step ( not timed )
    from sdot import OtProblem, SumOfDiracs
    from sdot.OtProblem import Iterative
    from sdot.distributions.Box import Box
    from loom.tensor.host import to_host
    host = lambda x: numpy.asarray( to_host( getattr( x, "raw", x ) ), dtype = numpy.float64 ).reshape( -1 )
    plan = OtProblem( SumOfDiracs( pos ), Box( numpy.zeros( d ), numpy.ones( d ) ) ).solve( Iterative( keep_weights = True, tol = 1e-6 ) )
    seq = [ numpy.zeros( n ) ] + [ host( h[ "weights" ] ) for h in plan.history if "weights" in h ]
    K = len( seq )
    print( f"  the weights of { K - 1 } Newton steps ( { plan.stats.get( 'status', '' ) } ), and Voronoi first" )

    if p.dump:
        with open( p.dump, "w" ) as f:
            f.write( f"# { name }, n = { n }, the final weights of a solve to equal masses ( bench_sequence )\n{ n }\n" )
            numpy.savetxt( f, numpy.column_stack( [ pos, seq[ -1 ] ] ), fmt = "%.17g" )

    def run( pos, seq ):
        t0 = time.perf_counter()
        bsp = AaBsp( pos, seq[ 0 ] )
        mem = memory if memory is not None or p.method != "calls" else 32
        pd = PowerDiagram( pos, weights = seq[ 0 ], boundaries = box, accelerator = bsp, kernel_dtype = kernel, memory = mem )
        if p.method == "walk":
            pd.use_sweep = False
        t1 = time.perf_counter()
        if p.method == "rings":
            masses, secs = pd._measures_sequence( numpy.stack( seq ) )
            secs = host( secs )
            m = numpy.asarray( to_host( masses.raw ) )[ -1 ]
            return t1 - t0, float( secs[ 0 ] ), float( secs[ 1: ].mean() ), m
        m = numpy.asarray( pd.measures ).reshape( -1 )
        t2 = time.perf_counter()
        for wk in seq[ 1: ]:
            pd.weights = wk
            m = numpy.asarray( pd.measures ).reshape( -1 )
        t3 = time.perf_counter()
        return t1 - t0, t2 - t1, ( t3 - t2 ) / ( len( seq ) - 1 ), m

    run( pos[ :1000 ], [ x[ :1000 ] * 0 for x in seq[ :2 ] ] )      # compiles
    benchlib.start_clock()                                      # ( the clocks of the timed calls: `hardware` reads them )
    best = None
    for _ in range( p.reps ):
        r = run( pos, seq )
        if best is None or sum( r[ :2 ] ) + ( K - 1 ) * r[ 2 ] < sum( best[ :2 ] ) + ( K - 1 ) * best[ 2 ]:
            best = r
    t_prep, t_first, t_next, m = best
    total = t_prep + t_first + ( K - 1 ) * t_next

    ns = lambda t: f"{ t / n * 1e9 :.0f}"
    p.results.update( benchlib.hardware() )
    p.results.update( n = n, dim = d, threads = benchlib.nb_threads(), kernel = p.kernel, method = p.method, sequence = K, t_prepare = t_prep, t_first = t_first,
                      t_next = t_next, t_total = total, ns_per_seed_next = t_next / n * 1e9, ns_per_seed_mean = total / K / n * 1e9,
                      sum_of_measures = float( m.sum() ) )
    header = [ "case", "method", "n", "threads", "kernel", "K", "prepare ns/seed", "first ns/seed", "next ns/seed", "mean per diagram ns/seed" ]
    print( benchlib.table( header, [ [ name, p.method, n, benchlib.nb_threads(), p.kernel, K, ns( t_prep ), ns( t_first ), ns( t_next ), ns( total / K ) ] ] ) )
    print( f"  min of { p.reps } runs from scratch; total { total :.3f} s; sum of the last measures { m.sum() :.6f}" )
