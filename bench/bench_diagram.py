"""ONE DIAGRAM: the cost of a power diagram at fixed weights, on the cases of the old C++ campaigns
( `nsdot/solvers_des_familles`, README § 3, § 11, § 19, on the CPU; `nsdot/gpu_des_familles` on the GPU ) --
to compare the python `sdot` with them.

    errand --env jax "bench_diagram"                                        # uniform 2D, 1e6 seeds
    errand --env jax "bench_diagram" --case=lines_voronoi,lines_equal       # a matrix: one run each
    errand --env lmo-numpy "bench_diagram" --case=uniform --dim=3 --threads=8 --pin=yes --kernel=double
    errand --env lmo-jax "bench_diagram" --case=uniform --dim=2 --kernel=float  # on the card

How it is timed ON THE CPU: the tree and the diagram are built ONCE, after two warm-up rounds ( the first compiles,
the second fills the neighbour memory ), and we keep the MINIMUM of `reps` ( 3 by default ). Three durations are
taken apart: `t_weights` ( `pd.weights = w`: the sort and the refresh of the weight majorants -- the old bench does
not time it, its Newton reports it as its own `majorants` column ), `t_measures` ( `pd.measures`, the cells: THIS
is what the old `diagramme` times, and the ratio `new / old` compares it ) and `t_convert` ( the copy to numpy ).

ON A CUDA CARD ( the loom device is a `CudaGpu`: `lmo-jax` ), the protocol of `gpu_des_familles`
( `doc/07-methode.md` ): after the two rounds above, `pd.measures` IN A LOOP for at least `--warmup` seconds
( 0.3: a card left idle while the CPU built the tree runs its first kernels at a reduced clock -- the old bench saw
17 instead of 13 ns/seed ), then the MINIMUM of `reps` ( 10 by default ) of two times:

  * KERNEL ONLY: the time the card spent in the kernels of the `measures` call, from CUDA events recorded around
    each launch ( `LOOM_KERNEL_TIMING=1`, `loom/devices/kernel_timing.py`, `CudaQueue.h` ). This is what the old
    GPU bench reports, and what the ratio `new / old` compares.
  * WALL: the whole call, from python to a finished result on the card ( the dispatch, the handler, the scratch,
    the overflow check ) -- what a user pays per diagram.

and, once, what the compiler made of the main kernel ( the longest one ): registers, local memory per thread,
resident blocks per SM and the occupancy they give. With `--kernel=float`, the ACCURACY against a `double` kernel
on the same cloud and tree ( `--accuracy` ): median, p99.99 and max over the cells of `| m_float - m_double | / m_double`.

A Voronoi cloud ( weights all zero ) is run WITHOUT weights by default ( `--weights=auto` ): the old engine
compiles its `POIDS = false` variant for it, with no majorant terms. `--weights=zeros` hands the zeros over,
which runs the weighted kernel: that is the cost of a Laguerre diagram that happens to have zero weights.
The old CPU campaign: 8 pinned threads, kernel `double`, minimum of the repetitions, the machine alone: see
`bench/README.md` for the protocol.

The reference numbers are those of `reference_lmo.py` ( CPU ) and `reference_lmo_gpu.py` ( GPU ); the ratio
`new / old` is > 1 where we are slower.
"""

from errand import Param, bench, require


CASE_CHOICES = [ "uniform", "lines_voronoi", "lines_equal", "planes_voronoi", "planes_equal", "grid_voronoi", "grid_sines", "grid_sharp" ]

if p := bench( "diagram",
               case      = Param( "uniform", choices = CASE_CHOICES, help = "the case ( see cases.py ); `uniform` uses --dim" ),
               dim       = Param( 2, help = "dimension of the `uniform` case ( 2 to 6; beyond 3D: CPU only, no reference row )" ),
               n         = Param( 0, help = "number of seeds ( 0: the case of the campaign: 1e6 for the uniform ones, the file's size otherwise )" ),
               wscale    = Param( 0.0, help = "uniform case: weights in [ -w h^2, w h^2 ] ( 0: Voronoi; the old bench's `--weights`; 0.3 is a Laguerre one )" ),
               threads   = Param( 0, help = "workers ( 0: all the cores, -1: the physical ones; the campaign: 8 )" ),
               pin       = Param( "yes", choices = [ "yes", "no", "env" ], help = "pin worker w to core w ( SDOT_PIN_THREADS ); `env`: leave the variable alone" ),
               kernel    = Param( "double", choices = [ "double", "float" ], help = "the kernel float type ( the CPU campaign: double )" ),
               leaf_size = Param( 10, help = "seeds per BSP leaf ( the campaign: 10 )" ),
               weights   = Param( "auto", choices = [ "auto", "zeros" ], help = "`auto`: no weights at all when they are all zero ( Voronoi, like the old engine ); `zeros`: the weighted kernel with zero weights" ),
               memory    = Param( -1, help = "neighbour memories per seed ( -1: the default of the dimension, 0: none )" ),
               reps      = Param( 0, help = "timed repetitions, we keep the minimum ( 0: 3 on the CPU, 10 on a GPU )" ),
               warmup    = Param( 0.3, help = "GPU: seconds of `measures` in a loop before the timed runs ( the old GPU bench: 0.3 )" ),
               accuracy  = Param( "auto", choices = [ "auto", "yes", "no" ], help = "compare with a `double` kernel run of the same diagram ( auto: on a GPU, for --kernel=float )" ),
               seed      = Param( 0, help = "seed of the uniform draw" ),
               device    = Param( "auto", choices = [ "auto", "cpu" ], help = "`cpu`: the CPU even where there is a card ( `LOOM_DEVICE=cpu`, `JAX_PLATFORMS=cpu` ); `auto`: loom's choice" ),
               kernels   = Param( "catalogue", choices = [ "catalogue", "compile" ],
                                  help = "`catalogue`: what loom serves ( a held build, or this machine behaving as the richest held level ); "
                                         "`compile`: compiled for this machine ( `LOOM_KERNELS=compile` )" ),
               target    = Param( "", help = "a CPU level to run as ( `LOOM_TARGET`: x86-64, x86-64-v2, x86-64-v3, x86-64-v4 ); empty: this machine" ),
               witness   = Param( "card", choices = [ "card", "generic" ],
                                  help = "the reference of --accuracy: `card` the card's double kernel, `generic` the generic double path "
                                         "( `use_card_cells = False`: the CPU's cell code, compiled for the card; slow in 3D ) -- with `generic` "
                                         "the double kernel is compared too" ),
               output    = Param( "measures", choices = [ "measures", "facets", "vjp", "moments", "adjacency", "complex", "dual" ],
                                  help = "GPU, 2D card kernel: what one call computes -- `measures`; `facets`: the measures AND the laplacian's CSR "
                                         "( Newton's turn: `_card_cells`, cells + COO + assembly ); `vjp`: the adjoint of the measures alone "
                                         "( the pullback, wrt the weights, or the positions without weights ); `moments`: measures + barycentres + costs. "
                                         "CPU and GPU: `adjacency`: the neighbours of every cell and their facets ( `hessian_rows`, what CGAL's "
                                         "triangulation + adjacency gives ); `complex`: the whole cell complex ( `cell_complex()` ); `dual`: the exact dual, the restricted regular "
                                         "triangulation ( `dual()`, what CGAL's triangulation gives )" ) ):
    require( exclusive = True )      # a timing: the machine to itself ( ADR 0014 )
    import numpy
    import benchlib
    import cases
    import reference_lmo
    import reference_lmo_gpu
    benchlib.set_threads( p.threads, p.pin )          # BEFORE the first kernel: the pool reads them once
    benchlib.set_kernel_timing()                      # BEFORE the first kernel too: each library reads it once
    benchlib.set_device( p.device )                # BEFORE importing loom: the device is decided once
    benchlib.set_kernels( p.kernels, p.target )     # BEFORE importing loom: the served level is decided once
    from sdot import AaBsp, PowerDiagram, box_half_spaces
    import loom
    import time

    on_gpu = bool( getattr( loom.resolved_device(), "is_cuda_gpu", False ) )
    reps = p.reps or ( 10 if on_gpu else 3 )
    name = f"uniform{ p.dim }d" if p.case == "uniform" else p.case
    pos, w, d = cases.case( name, n = p.n or None, seed = p.seed, wscale = p.wscale )
    n = len( pos )
    kernel = "FP64" if p.kernel == "double" else "FP32"
    memory = None if p.memory < 0 else p.memory
    print( "  " + benchlib.env_report() + "; " + benchlib.driver_line() )
    print( "  CPU level: " + benchlib.served_level() )

    unweighted = p.weights == "auto" and not numpy.any( w )
    w_arg = None if unweighted else w
    print( f"  weights: { 'none ( Euclidean kernel, like the old POIDS = false )' if unweighted else 'given ( weighted kernel )' }" )

    # the tree is built once, and warmed up on a small prefix so that `t_build` does not measure a compilation ( nor the first
    # diagram: a whole diagram on the prefix compiles its kernels )
    small = AaBsp( pos[ :1000 ], None if unweighted else w[ :1000 ], max_seeds_per_leaf = p.leaf_size )
    if p.output == "measures":
        PowerDiagram( pos[ :1000 ], weights = None if unweighted else w[ :1000 ], boundaries = box_half_spaces( [ 0 ] * d, [ 1 ] * d ),
                      accelerator = small, kernel_dtype = kernel, memory = memory ).measures
    t = time.perf_counter()
    bsp = AaBsp( pos, w_arg, max_seeds_per_leaf = p.leaf_size )
    t_build = time.perf_counter() - t

    t = time.perf_counter()
    pd = PowerDiagram( pos, weights = w_arg, boundaries = box_half_spaces( [ 0 ] * d, [ 1 ] * d ), accelerator = bsp,
                       kernel_dtype = kernel, memory = memory )
    # ONE diagram, from the tree alone: the same weights at every timed call, so the rings would start from the graph of the very
    # diagram they make ( every cell right at once ), which no step of a solve ever sees. Rings from a previous diagram at other
    # weights: `bench_sequence.py` ( Hugo, 2026-12-08 )
    pd.use_sweep = False
    t_ctor = time.perf_counter() - t
    print( f"  positions as { benchlib.dtype_of( pd.sorted_positions ) } ( TF ), kernel { kernel }" )

    timing = benchlib.KernelTiming() if on_gpu else None
    if p.output not in ( "measures", "adjacency", "complex", "dual" ) and not ( on_gpu and pd._card_variant() is not None ):
        raise ValueError( f"--output={ p.output }: the card kernel only ( a CUDA device, 2D or 3D )" )
    pullback = None
    if p.output == "vjp":                             # the forward once: what is timed is the pullback
        import jax
        if unweighted:
            def fwd( x ):
                return PowerDiagram( x, boundaries = box_half_spaces( [ 0 ] * d, [ 1 ] * d ), accelerator = bsp,
                                     kernel_dtype = kernel ).measures
            _, pullback = jax.vjp( fwd, pos )
        else:
            def fwd( x ):
                pd.weights = x
                return pd.measures
            _, pullback = jax.vjp( fwd, w )
        cot = numpy.random.default_rng( 1 ).normal( size = n )

    def call():
        if p.output == "measures":
            return pd.measures                  # the cells: what the old `diagramme` times
        if p.output == "vjp":
            return pullback( cot )[ 0 ]
        if p.output == "adjacency":                   # the neighbours per cell ( their count stands for the measures )
            return pd.hessian_rows()[ 0 ]
        if p.output == "dual":                        # the simplices, `[ m, d + 1 ]`
            return pd.dual()
        if p.output == "complex":                     # the number of facets per dimension stands for the measures
            cc = pd.cell_complex()
            return numpy.array( [ cc.nb_faces( k ) for k in range( d + 1 ) ], dtype = float )
        out = pd._card_cells( facets = p.output == "facets", moments = p.output == "moments" )
        benchlib.block_until_ready( out[ "val" ] if p.output == "facets" else out[ "cost" ] )
        return out[ "measures" ]

    def once():
        t0 = time.perf_counter()
        if not unweighted and p.output != "vjp":
            pd.weights = w
            getattr( pd, "_fresh_majorants", lambda: None )()   # ( the setter is lazy: the majorants are the weights' time, as documented above )
        t1 = time.perf_counter()
        if timing:
            timing.reset()                            # waits for what is in flight ( the weights ) and zeroes
            t1 = time.perf_counter()
        meas = call()
        benchlib.block_until_ready( meas )            # a GPU result is asynchronous: the wall time waits for it
        t2 = time.perf_counter()
        k = timing.read() if timing else None
        m = numpy.asarray( meas ).reshape( -1 )
        t3 = time.perf_counter()
        return ( t1 - t0, t2 - t1, t3 - t2 ), m, k

    t_first = sum( once()[ 0 ][ :2 ] )                # warm-up: the first diagram, cold ( compiled on the prefix for `measures` )
    once()                                            # and this one fills the memory
    benchlib.start_clock()                            # ( the clocks of the timed calls: `hardware` reads them )
    nb_warm, t_warm = 0, time.perf_counter()
    if on_gpu:                                        # and the card goes back to its clock
        while nb_warm < 2 or time.perf_counter() - t_warm < p.warmup:
            once()
            nb_warm += 1
    t_warm = time.perf_counter() - t_warm

    ts, m, k = once()
    t_weights, best, t_convert = ts
    best_kernel = k and k[ "ms" ] * 1e-3
    kernels = k
    for _ in range( reps - 1 ):
        ts, _, k = once()
        t_weights, best, t_convert = min( t_weights, ts[ 0 ] ), min( best, ts[ 1 ] ), min( t_convert, ts[ 2 ] )
        if k and k[ "ms" ] * 1e-3 < best_kernel:
            best_kernel, kernels = k[ "ms" ] * 1e-3, k

    # -- FROM SCRATCH, the whole chain again: the tree, the diagram and its first measures. Its first run at this size is a
    # warm-up ( on a card: what compiles at a new size ), then the minimum of `reps`, wall and, on a card, kernels
    t_scratch = k_scratch = None
    if p.output == "measures":
        for rep in range( reps + 1 ):
            if timing:
                timing.reset()
            t = time.perf_counter()
            pd_s = PowerDiagram( pos, weights = w_arg, boundaries = box_half_spaces( [ 0 ] * d, [ 1 ] * d ),
                                 accelerator = AaBsp( pos, w_arg, max_seeds_per_leaf = p.leaf_size ), kernel_dtype = kernel, memory = memory )
            benchlib.block_until_ready( pd_s.measures )
            ts_ = time.perf_counter() - t
            ks = timing.read() if timing else None
            del pd_s
            if rep == 0:
                continue
            t_scratch = ts_ if t_scratch is None else min( t_scratch, ts_ )
            if ks:
                k_scratch = ks[ "ms" ] * 1e-3 if k_scratch is None else min( k_scratch, ks[ "ms" ] * 1e-3 )

    # -- the accuracy, against a double kernel on the same tree
    acc = None
    if p.output == "measures" and ( p.accuracy == "yes" or ( p.accuracy == "auto" and on_gpu and ( p.kernel == "float" or p.witness == "generic" ) ) ):
        if p.kernel == "double" and p.witness == "card":
            print( "  accuracy: the kernel is already double ( it is the reference )" )
        else:
            pd64 = PowerDiagram( pos, weights = w_arg, boundaries = box_half_spaces( [ 0 ] * d, [ 1 ] * d ), accelerator = bsp,
                                 kernel_dtype = "FP64", memory = memory )
            if p.witness == "generic":
                pd64.use_card_cells = False
                print( "  accuracy witness: the generic double path ( `use_card_cells = False` )" )
            pd64.measures                             # the memory, as for the timed one
            m64 = numpy.asarray( pd64.measures ).reshape( -1 )
            acc = benchlib.accuracy( m, m64 )

    # -- the old number to compare with
    ns = best / n * 1e9
    p.results.update( benchlib.hardware() )
    p.results[ "n" ] = n
    p.results[ "dim" ] = d
    p.results[ "threads" ] = benchlib.nb_threads()
    p.results[ "kernel" ] = p.kernel
    p.results[ "t_diagram" ] = best
    p.results[ "t_measures" ] = best
    p.results[ "t_weights" ] = t_weights
    p.results[ "t_convert" ] = t_convert
    p.results[ "weights_given" ] = int( not unweighted )
    p.results[ "ns_per_seed" ] = ns
    p.results[ "t_bsp_build" ] = t_build
    p.results[ "t_ctor" ] = t_ctor
    if p.output == "measures":                        # FROM SCRATCH: the tree, the diagram and its first measures ( above )
        p.results[ "t_first" ] = t_first
        p.results[ "t_scratch" ] = t_scratch
        p.results[ "ns_per_seed_scratch" ] = t_scratch / n * 1e9
        if k_scratch is not None:
            p.results[ "ns_per_seed_scratch_kernel" ] = k_scratch / n * 1e9
    p.results[ "sum_of_measures" ] = float( m.sum() )
    p.results[ "reps" ] = reps
    p.results[ "output" ] = p.output
    if p.output == "dual":
        p.results[ "simplices" ] = len( m ) // ( d + 1 )
    if acc:
        for key, v in acc.items():
            p.results[ f"acc_{ key }" ] = v

    if not on_gpu:
        mem_kind = "none" if p.memory == 0 else "memo"
        wkind = "laguerre" if p.wscale else None
        ref = reference_lmo.diagram_ref( name, n, mem_kind, wkind ) or reference_lmo.diagram_ref( name, n, None, wkind )
        if ref:
            p.results[ "ref_seconds" ] = ref[ "seconds" ]
            p.results[ "ref_ns_per_seed" ] = ref[ "ns_per_seed" ]
            p.results[ "ratio_new_old" ] = ns / ref[ "ns_per_seed" ]

        header = [ "case", "n", "threads", "kernel", "time s", "ns/seed", "old ns/seed", "new/old", "old = " ]
        if p.output != "measures":
            ref = None                                # the old numbers are for the measures
            p.results.pop( "ref_seconds", None ); p.results.pop( "ref_ns_per_seed", None ); p.results.pop( "ratio_new_old", None )
        row = [ name + ( f" w~{ p.wscale }h2" if p.wscale else "" ) + ( "" if p.output == "measures" else f" [{ p.output }]" ), n, benchlib.nb_threads(), p.kernel, f"{ best :.4f}", f"{ ns :.0f}",
                "-" if not ref else f"{ ref[ 'ns_per_seed' ] :.0f}",
                benchlib.ratio( ns, ref and ref[ "ns_per_seed" ] ), "-" if not ref else f"{ ref[ 'stage' ] } { ref[ 'source' ] }" ]
        print( benchlib.table( header, [ row ] ) )
        print( f"  min of { reps }; apart from the cells: weights set { t_weights * 1e3 :.1f} ms ( { t_weights / n * 1e9 :.0f} ns/seed ), "
               f"copy to numpy { t_convert * 1e3 :.1f} ms; tree built in { t_build * 1e3 :.0f} ms, diagram built in { t_ctor * 1e3 :.0f} ms, "
               + ( f"from scratch ( min of { reps } ) { t_scratch * 1e3 :.0f} ms, " if t_scratch is not None else "" )
               + ( f"sum of the measures { m.sum() :.6f}" if p.output == "measures" else
                   f"neighbours per cell { m.mean() :.2f}" if p.output == "adjacency" else
                   f"{ len( m ) // ( d + 1 ) } simplices ( { len( m ) / ( d + 1 ) / n :.2f} per seed )" if p.output == "dual" else f"faces per dimension { m.astype( int ).tolist() }" )
               + ( "" if ref else "  ( no old number at this n )" ) )
        if acc:
            print( "  accuracy against a double kernel: " + benchlib.accuracy_line( acc ) )
    else:
        # -- THE GPU ROW: kernel only ( what the old GPU bench times ) and wall, the main kernel's resources
        ref = reference_lmo_gpu.gpu_ref( name, n, p.kernel )
        acc_ref = reference_lmo_gpu.gpu_accurate_ref( name, n, p.kernel )
        cpu_ref = reference_lmo_gpu.CPU_WITNESS.get( ( name, p.kernel ) )
        main = kernels[ "main" ] if kernels else None
        ns_k = best_kernel / n * 1e9 if best_kernel is not None else None
        p.results[ "t_kernel" ] = best_kernel if best_kernel is not None else -1
        p.results[ "ns_per_seed_kernel" ] = ns_k if ns_k is not None else -1
        p.results[ "ns_per_seed_wall" ] = ns
        p.results[ "warmup_s" ] = t_warm
        p.results[ "warmup_calls" ] = nb_warm
        if main:
            for key in ( "regs", "local_bytes", "static_shared", "block", "grid", "blocks_per_sm", "occupancy", "count" ):
                p.results[ f"main_{ key }" ] = main[ key ]
            p.results[ "nb_launches" ] = kernels[ "count" ]
        if p.output != "measures":
            ref = acc_ref = cpu_ref = None            # the old numbers are for the measures
        if ref and ns_k is not None:
            p.results[ "ref_ns_per_seed" ] = ref[ "ns_per_seed" ]
            p.results[ "ratio_new_old" ] = ns_k / ref[ "ns_per_seed" ]

        header = [ "case", "n", "kernel", "kernel ns/seed", "wall ns/seed", "regs", "occup.", "local B", "old ns/seed", "new/old", "old = " ]
        row = [ name + ( f" w~{ p.wscale }h2" if p.wscale else "" ) + ( "" if p.output == "measures" else f" [{ p.output }]" ), n, p.kernel,
                "-" if ns_k is None else f"{ ns_k :.1f}", f"{ ns :.1f}",
                main[ "regs" ] if main else "-",
                f"{ main[ 'occupancy' ] * 100 :.0f} % ( { main[ 'blocks_per_sm' ] } x { main[ 'block' ] } )" if main else "-",
                main[ "local_bytes" ] if main else "-",
                "-" if not ref else f"{ ref[ 'ns_per_seed' ] :g}",
                benchlib.ratio( ns_k, ref and ref[ "ns_per_seed" ] ),
                "-" if not ref else f"{ ref[ 'variant' ] } { ref[ 'source' ].split( ' ( ' )[ 0 ].split( ';' )[ 0 ] }" ]
        print( benchlib.table( header, [ row ] ) )
        if acc_ref is not ref and acc_ref and ns_k is not None:
            print( f"  the accurate old float kernel { acc_ref[ 'variant' ] }: { acc_ref[ 'ns_per_seed' ] } ns/seed, new/old { ns_k / acc_ref[ 'ns_per_seed' ] :.2f}" )
        if cpu_ref and ns_k is not None:
            print( f"  the old CPU witness ( 8 threads, same float ): { cpu_ref } ns/seed, i.e. x{ cpu_ref / ns_k :.1f} for this kernel" )
        if kernels:
            print( f"  kernels of the call ( best rep ): " + "; ".join(
                f"{ x[ 'code_name' ] }#{ x[ 'slot' ] } { x[ 'ms' ] :.3f} ms x{ x[ 'count' ] } ( { x[ 'regs' ] } regs, { x[ 'local_bytes' ] } B local, "
                f"grid { x[ 'grid' ] } x { x[ 'block' ] }, { x[ 'blocks_per_sm' ] } blocks/SM )" for x in kernels[ "all" ] ) )
        else:
            print( "  kernel-only time not available ( no timing entry point in the libraries: " + ", ".join( benchlib.KernelTiming.missing() ) + " )" )
        print( f"  min of { reps } after { nb_warm } warm-up calls in { t_warm * 1e3 :.0f} ms; weights set { t_weights * 1e3 :.2f} ms, "
               f"copy to numpy { t_convert * 1e3 :.2f} ms; tree built in { t_build * 1e3 :.0f} ms, diagram built in { t_ctor * 1e3 :.0f} ms, "
               f"sum of the measures { m.sum() :.9f}" + ( "" if ref else "  ( no old GPU number for this case )" ) )
        if acc:
            line = f"  accuracy against the { 'generic double path' if p.witness == 'generic' else 'double card kernel' } ( same tree ): " + benchlib.accuracy_line( acc )
            if acc_ref and acc_ref.get( "accuracy" ):
                a = acc_ref[ "accuracy" ]
                line += f"; old { acc_ref[ 'variant' ] }: " + ", ".join( f"{ key } { v :.1e}" for key, v in a.items() )
            print( line )
