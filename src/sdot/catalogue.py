"""What PRODUCES the catalogue of sdot:  python -m sdot.catalogue

The standard usage of sdot (`provoke`), with the loops to time (`loom.bench_loop`) where the architecture of a kernel is a
choice; the rest -- the loops on the hardware, the collection of the kernels, the timings, the choices, what to leave out of
the wheel -- is `loom.catalogue.build`.

A kernel that is not triggered here is not in the catalogue: it will be compiled on the user's machine (`auto` mode), or
will be missing (`LOOM_KERNELS=catalogue`). The list is therefore a DECISION: what a standard usage does, in 2D and 3D, in
Voronoi and Laguerre, with both kernel floats, the uniform density and an image, and their derivatives.

`level_workloads` is what decides which x86 levels are shipped at all ( see `loom.catalogue.build` ).
"""
from pathlib import Path

import numpy as np


def provoke():
    import loom
    from loom.benchmark import synchronise as wait
    from sdot.PowerDiagram import PowerDiagram, box_half_spaces
    from sdot.Cell import Cell
    from sdot.distributions.Image import Image
    from sdot.distributions.SumOfGaussians import SumOfGaussians

    rng = np.random.default_rng( 0 )
    own = _own_arrays()
    for d in ( 2, 3 ):
        n = 200
        pos = own( rng.uniform( 0.05, 0.95, size = ( n, d ) ) )
        w = own( rng.uniform( -0.3, 0.3, n ) * n ** ( -2.0 / d ) )
        box = box_half_spaces( [ 0 ] * d, [ 1 ] * d )
        for kernel in ( "FP32", "FP64" ):
            for weights in ( None, w ):
                for acc in ( "plain", None ):
                    pd = PowerDiagram( pos, weights = weights, boundaries = box, accelerator = acc, kernel_dtype = kernel )
                    wait( pd.measures.value )
                    pd.moments
                    pd.hessian_rows()
                    pd.cells
                    # derivatives of the measures: with respect to the positions, then the weights
                    _vjp( lambda p: PowerDiagram( p, weights = weights, boundaries = box, accelerator = acc, kernel_dtype = kernel ).measures, pos )
                    if weights is not None:
                        _vjp( lambda q: PowerDiagram( pos, weights = q, boundaries = box, accelerator = acc, kernel_dtype = kernel ).measures, w )
        # an image density, and a sum of Gaussians
        img = Image( values = own( rng.uniform( 0.5, 1.5, size = ( 16, ) * d ) ) )
        pd = PowerDiagram( pos * 16, boundaries = box_half_spaces( [ 0 ] * d, [ 16 ] * d ), distribution = img )
        wait( pd.measures.value )
        pd.moments
        if d == 2:
            sog = SumOfGaussians( positions = pos[ :4 ], sigmas = [ 0.1 ] * 4, weights = [ 1.0 ] * 4 )
            pd = PowerDiagram( pos, boundaries = box, distribution = sog )
            wait( pd.measures.value )
            _vjp( lambda p: PowerDiagram( p, boundaries = box, distribution = sog ).measures, pos )

    # THE TRANSPORT ( `OtProblem.solve` ): one kernel per ( dimension, storage, density ) -- on CPU only,
    # where the solver lives ( `sdot/sdotplan/` ); an image and Gaussians in 2D, an image in 3D
    from sdot.OtProblem import Iterative, OtProblem, Tuning
    from sdot.distributions.SumOfDiracs import SumOfDiracs
    if loom.resolved_device().is_cpu:
        for d in ( 2, 3 ):
            pos = own( rng.uniform( 0.05, 0.95, size = ( 100, d ) ) )
            img = Image( values = own( rng.uniform( 0.5, 1.5, size = ( 8, ) * d ) ), origin = [ 0.0 ] * d, pixel_frame = ( np.eye( d ) / 8 ).tolist() )
            for acc in ( None, "plain" ):
                plan = OtProblem( SumOfDiracs( pos ), img ).solve( Iterative( max_iter = 20, tuning = Tuning( accelerator = acc ) ) )
                plan.cost_and_position_grad()
            if d == 2:
                sog = SumOfGaussians( positions = pos[ :4 ], sigmas = [ 0.1 ] * 4, weights = [ 1.0 ] * 4 )
                OtProblem( SumOfDiracs( pos ), sog ).solve( Iterative( max_iter = 20 ) )
    else:
        # ON A CARD: the solve is a heavy unit per ( dimension, density, precision ) behind a light handler per call
        # ( `SdotPlanNd._card_solve_unit` ). A call of another shape than these compiles its handler only: the unit comes from
        # the catalogue ( `loom.catalogue.lookup_unit` ). The densities of a standard use, the three precisions.
        for d in ( 2, 3 ):
            pos = own( rng.uniform( 0.05, 0.95, size = ( 200, d ) ) )
            frame = ( np.eye( d ) / 8 ).tolist()
            targets = [ Image( values = np.ones( ( 1, ) * d ), origin = [ 0.0 ] * d, pixel_frame = np.eye( d ).tolist() ),
                        Image( values = rng.uniform( 0.5, 1.5, size = ( 8, ) * d ), origin = [ 0.0 ] * d, pixel_frame = frame ),
                        SumOfGaussians( positions = rng.uniform( 0.3, 0.7, size = ( 2, d ) ), sigmas = [ 0.1 ] * 2, weights = [ 1.0 ] * 2,
                                        support_box = ( [ 0 ] * d, [ 1 ] * d ) ) ]
            if d == 2:
                targets.append( Image( values = rng.uniform( 0.5, 1.5, size = ( 8, 8, 4 ) ), origin = [ 0.0, 0.0 ], pixel_frame = frame, degree = 1 ) )   # 4 = ( degree + 1 )^2 Bernstein coefficients per pixel
            for tgt in targets:
                for precision in ( "fp64", "fp32", "auto" ):
                    OtProblem( SumOfDiracs( pos ), tgt ).solve( Iterative( max_iter = 20, on_failure = "ignore", precision = precision ) )

    # the cell alone, what `Cell` exposes
    for d in ( 2, 3 ):
        c = Cell.make_hypercube( d, [ 0 ] * d, np.eye( d ).tolist() )
        c.cut( [ 1.0 ] * d, 1.0 )
        wait( c.measure.value )

    drawn()
    documented()
    examples()
    timed()


# What the documentation shows ( docs/snippets ): a user starts with these, so their kernels are in the catalogue -- whatever
# settings they use by default. The list is the `checks` of `[tool.loom.release]` in pyproject.toml: `python -m loom.release`
# runs the same files on the installed wheel with `LOOM_KERNELS=catalogue`, so a kernel missing here fails the release instead of
# compiling on a user's machine.
ROOT = Path( __file__ ).resolve().parents[ 2 ]
SNIPPETS = ROOT / "docs" / "snippets"


def _documented():
    import tomllib
    checks = tomllib.loads( ( ROOT / "pyproject.toml" ).read_text() )[ "tool" ][ "loom" ][ "release" ][ "checks" ]
    return [ Path( c ).name for c in checks if ( ROOT / c ).parent == SNIPPETS ]


def documented():
    """Run the snippets of the release checks ( `_documented` ), as a user would ( their numpy inputs go to the framework in force ), in a scratch
    directory ( one writes a page ). A snippet of a framework that is not installed, or that does not run on this device ( the
    numpy driver on a card ), is skipped; the `hello_<framework>` of each framework runs only under that framework."""
    import contextlib, io, runpy, tempfile, os
    from loom.drivers.Framework import UnsupportedDevice
    from loom.drivers import framework_defaults
    mine = str( framework_defaults.framework() )
    if not SNIPPETS.is_dir():
        raise SystemExit( f"sdot.catalogue: { SNIPPETS } is missing -- the catalogue is built from a checkout, with its docs" )
    here = os.getcwd()
    with tempfile.TemporaryDirectory() as scratch:
        os.chdir( scratch )
        try:
            for name in _documented():
                if name.startswith( "hello_" ) and name != f"hello_{ mine }.py":
                    continue                            # a framework's own hello: a user of that framework runs it
                try:
                    with contextlib.redirect_stdout( io.StringIO() ):
                        runpy.run_path( str( SNIPPETS / name ), run_name = "__main__" )
                except ( ModuleNotFoundError, UnsupportedDevice ) as e:
                    print( f"   { name }: skipped ( { e } )", flush = True )
        finally:
            os.chdir( here )


# THE EXAMPLES: the scripts of the gallery ( docs/examples ) and those of pysdot ( docs/examples/pysdot, run through `sdot.pysdot`
# like a user's pysdot code ) trigger the kernels a user reaches next. Each runs in this process for a bounded time, in a copy of the
# tree in a scratch directory ( they write pages ): what it has asked of loom by then is in the catalogue, the rest of a long run asks
# for the same again. `scripts/check_examples.py` runs them on the installed wheel with `LOOM_KERNELS=catalogue`, for a shorter time.
EXAMPLES_BUILD_SECONDS = 60         # compiling included
EXAMPLES_CHECK_SECONDS = 30         # nothing to compile
EXAMPLES_SKIP = { "__init__.py", "test_dask.py", "image_correlation_pyxel.py", "FluidSystem.py", "fast_marching.py" }


class ExampleTimeUp( BaseException ):
    """raised in the main thread when an example has had its time ( not an Exception: an example's `except Exception` lets it through )"""


def example_files( root = ROOT ):
    """`[ ( path, kind ) ]`, kind `docs` or `pysdot`"""
    base = Path( root ) / "docs" / "examples"
    return [ ( p, "pysdot" if "pysdot" in p.relative_to( base ).parts else "docs" ) for p in sorted( base.rglob( "*.py" ) )
             if p.name not in EXAMPLES_SKIP and "util" not in p.relative_to( base ).parts ]


def run_example( path, kind, seconds, root = ROOT, strict = False ):
    """Runs one example for at most `seconds`. Returns "done", "time up", or why it did not run ( a missing module, an error of the
    script itself: said, not raised ). With `strict`, a kernel missing from the catalogue is raised ( `LOOM_KERNELS=catalogue` )."""
    import ctypes, os, runpy, shutil, sys, tempfile, threading
    os.environ.setdefault( "MPLBACKEND", "Agg" )
    here, main = os.getcwd(), threading.get_ident()
    with tempfile.TemporaryDirectory() as scratch:
        scratch = Path( scratch )
        shutil.copytree( Path( root ) / "docs" / "examples", scratch / "docs" / "examples", ignore = shutil.ignore_patterns( "__pycache__" ) )
        ( scratch / "docs" / "public" / "examples" / "img" ).mkdir( parents = True )
        for asset in ( "potato.png", ):                           # an input of the gallery, among the pictures it writes
            if ( Path( root ) / "docs" / "public" / "examples" / "img" / asset ).is_file():
                shutil.copy2( Path( root ) / "docs" / "public" / "examples" / "img" / asset, scratch / "docs" / "public" / "examples" / "img" / asset )
        script = scratch / "docs" / "examples" / Path( path ).relative_to( Path( root ) / "docs" / "examples" )
        finished = threading.Event()
        def watch():
            if not finished.wait( seconds ):
                ctypes.pythonapi.PyThreadState_SetAsyncExc( ctypes.c_ulong( main ), ctypes.py_object( ExampleTimeUp ) )
        threading.Thread( target = watch, daemon = True ).start()
        path_before, argv_before = list( sys.path ), list( sys.argv )
        os.chdir( scratch )
        try:
            if kind == "pysdot":
                import sdot.pysdot
                sdot.pysdot.install()
            sys.path.insert( 0, str( script.parent ) )
            sys.argv = [ str( script ) ]
            import contextlib, io
            with contextlib.redirect_stdout( io.StringIO() ):
                runpy.run_path( str( script ), run_name = "__main__" )
            return "done"
        except ExampleTimeUp:
            return "time up"
        except SystemExit:
            return "done"
        except Exception as e:                       # the script's own trouble ( a module it needs ): not the catalogue's
            if strict and "LOOM_KERNELS=catalogue" in str( e ):
                raise
            return f"not run ( { type( e ).__name__ }: { str( e )[ :120 ] } )"
        finally:
            finished.set()
            os.chdir( here )
            sys.path[ : ] = path_before
            sys.argv[ : ] = argv_before


def examples( root = ROOT, seconds = EXAMPLES_BUILD_SECONDS, strict = False ):
    """Runs `example_files` ( `run_example` ), saying how each went. The numpy driver on a card is skipped, as in `documented`."""
    import loom
    from loom.drivers.Framework import UnsupportedDevice
    if not loom.resolved_device().is_cpu:
        print( "   examples: not run on a card ( the numpy API of the gallery runs on the CPU kernels; a card is for the snippets above )", flush = True )
        return
    for path, kind in example_files( root ):
        name = f"{ kind }/{ path.name }"
        try:
            outcome = run_example( path, kind, seconds, root = root, strict = strict )
        except UnsupportedDevice as e:
            outcome = f"skipped ( { e } )"
        print( f"   example { name }: { outcome }", flush = True )
        # an example stopped by the clock leaves its frames ( and their arrays ) in the traceback of the exception: freed before the next
        # one, else the sixteen of them pile up and the 3D timing that follows runs out of memory ( Windows, 16 GB: fast-fail 0xC0000409 )
        import gc
        gc.collect()


def drawn():
    """What a page of the visualizer asks of the kernels besides the diagram itself: the outline of the domain ( an unbounded cell cut by
    the domain ), in 2D and 3D. The gallery draws it after its first frames, which a slow machine never reaches within the time given to an example."""
    from sdot import Visualizer, PowerDiagram
    from sdot.PowerDiagram import box_half_spaces
    rng = np.random.default_rng( 0 )
    for d in ( 2, 3 ):
        pd = PowerDiagram( _own_arrays()( rng.uniform( 0.1, 0.9, size = ( 20, d ) ) ), boundaries = box_half_spaces( [ 0 ] * d, [ 1 ] * d ), accelerator = None )
        pd.add_to_viz( Visualizer( title = "outline" ), seeds = False, domain = True, domain_color = "#888888" )


def timed():
    """The kernels whose architecture is a CHOICE: run at a size where they dominate, timed on every architecture the
    machine can behave as (`loom.bench_loop`; a plain loop that runs once when nothing is being built)."""
    # what the usage above left on a card ( Torch keeps what it freed in a cache ) must not stand in the way of the 5 GB scratch of the
    # moments of 2e5 points in 3D ( `RESOURCE_EXHAUSTED` on an 11 GB card, torch pass of 2026-12-09 )
    import gc, sys
    gc.collect()
    if "torch" in sys.modules and sys.modules[ "torch" ].cuda.is_available():
        sys.modules[ "torch" ].cuda.empty_cache()
    from sdot.PowerDiagram import PowerDiagram, box_half_spaces
    from sdot.distributions.Image import Image
    from sdot.SdotPlan1d import SdotPlan1d
    from sdot.distributions.SumOfDiracs1d import SumOfDiracs1d
    import loom
    from loom.benchmark import synchronise as wait
    rng = np.random.default_rng( 0 )
    n = 200000 if loom.resolved_device().is_cpu else 20000      # on a card the timing decides nothing ( levels are CPU ); the 3D moments of 2e5 points ask 5 GB of scratch
    own = _own_arrays()
    pos = own( rng.uniform( 0.05, 0.95, size = ( n, 3 ) ) )
    box = box_half_spaces( [ 0 ] * 3, [ 1 ] * 3 )
    for _ in loom.bench_loop( "power_diagram_measures" ):
        wait( PowerDiagram( pos, boundaries = box, accelerator = None ).measures.value )
    for _ in loom.bench_loop( "power_diagram_moments" ):
        PowerDiagram( pos, boundaries = box, accelerator = None ).moments

    m = 1000000
    src = SumOfDiracs1d( positions = own( np.sort( rng.uniform( 0, 1, m ) ) ) )
    img = Image( values = own( rng.uniform( 0.5, 1.5, 20000 ) ) )
    for _ in loom.bench_loop( "update_outputs_SdotPlan1d" ):
        float( SdotPlan1d( src, img ).cost )


def _own_arrays():
    """The arrays of the framework in force (Torch does not mix its tensors with numpy's; Jax does)."""
    from loom.drivers import framework_defaults
    import loom
    return ( lambda a: a ) if framework_defaults.framework_name() == "jax" else loom.array


def _vjp( f, x ):
    """A backward pass, to trigger the `bwd` kernel of `f` (same path as `check_grad`). A framework without autodiff (numpy, cupy)
    has none, hence no such kernel."""
    import loom
    probe = f( x )
    dense_shape = tuple( probe.shape )
    crop = lambda t: t.raw[ tuple( slice( 0, s ) for s in dense_shape ) ]
    try:
        out, pullback = loom.vjp( lambda v: crop( f( v ) ), x )
    except NotImplementedError:
        return
    pullback( loom.random( out.shape, seed = 0 ) )


def level_workloads():
    """What decides which x86 levels the wheels carry ( `loom.catalogue.build( levels = ... )` ): the operations of a standard
    use, at sizes where the kernels dominate, equal weights. Each is timed at every level; a level that gains too little on
    them is not shipped, and its machines run the poorer one kept ( on lmo, 2026-10-20, before the `cells` workloads: v3 0.94 of the
    baseline, v4 0.98, v2 1.00 ). Built when called: the arrays are those of the framework in force."""
    from loom.benchmark import synchronise as wait
    from sdot.PowerDiagram import PowerDiagram, box_half_spaces
    from sdot.distributions.Image import Image
    from sdot.distributions.SumOfDiracs import SumOfDiracs
    from sdot.distributions.SumOfDiracs1d import SumOfDiracs1d
    from sdot.SdotPlan1d import SdotPlan1d
    from sdot.OtProblem import Iterative, OtProblem
    rng = np.random.default_rng( 0 )
    own = _own_arrays()
    p2, p3 = own( rng.uniform( 0.01, 0.99, ( 1000000, 2 ) ) ), own( rng.uniform( 0.01, 0.99, ( 200000, 3 ) ) )
    w2 = own( rng.uniform( -0.3, 0.3, 1000000 ) / 1000000 )
    b2, b3, b256 = box_half_spaces( [ 0 ] * 2, [ 1 ] * 2 ), box_half_spaces( [ 0 ] * 3, [ 1 ] * 3 ), box_half_spaces( [ 0 ] * 2, [ 256 ] * 2 )
    img = own( rng.uniform( 0.5, 1.5, ( 256, 256 ) ) )
    s1, i1 = own( np.sort( rng.uniform( 0, 1, 1000000 ) ) ), own( rng.uniform( 0.5, 1.5, 20000 ) )
    ot = own( rng.uniform( 0.05, 0.95, ( 20000, 2 ) ) )
    return {
        # THE CELLS, the diagram prepared once per level: what a solve repeats, and what the level changes ( the 2D register
        # kernel is `SimdVec<double,8>`: x86-64 has no register permute for it, AVX2 two ymm, AVX-512 one zmm ). A new
        # diagram per call would time the tree as well, which the level barely moves and which then hides the cells.
        "cells 2D 1e6 Voronoi":     _cells( p2, None, b2 ),
        "cells 2D 1e6 Laguerre":    _cells( p2, w2, b2 ),
        "cells 3D 2e5":             _cells( p3, None, b3 ),
        "measures 2D 1e6 Laguerre": lambda: wait( PowerDiagram( p2, weights = w2, boundaries = b2 ).measures.value ),
        "measures 3D 2e5":          lambda: wait( PowerDiagram( p3, boundaries = b3 ).measures.value ),
        "moments 3D 2e5":           lambda: PowerDiagram( p3, boundaries = b3 ).moments,
        "hessian 2D 1e6":           lambda: PowerDiagram( p2, weights = w2, boundaries = b2 ).hessian_rows(),
        "image measures 2D 1e6":    lambda: wait( PowerDiagram( p2 * 256, boundaries = b256, distribution = Image( values = img ) ).measures.value ),
        "SdotPlan1d 1e6":           lambda: float( SdotPlan1d( SumOfDiracs1d( positions = s1 ), Image( values = i1 ) ).cost ),
        "OT solve 2D 2e4 image":    lambda: OtProblem( SumOfDiracs( ot ), Image( values = img, origin = [ 0.0, 0.0 ],
                                                       pixel_frame = ( np.eye( 2 ) / 256 ).tolist() ) ).solve( Iterative( max_iter = 30 ) ),
    }


def _cells( positions, weights, boundaries ):
    """a workload that times the measures of ONE diagram per level: built on the first call at a level ( the warm-up of
    `_time_levels`, which also compiles ), then measured again with the weights set anew ( what a Newton step does ).
    Keyed by the level the device behaves as: a diagram lays out its buffers for the level it was built at."""
    import loom
    from loom.benchmark import synchronise as wait
    from sdot.PowerDiagram import PowerDiagram
    built = {}
    def run():
        level = loom.resolved_device().catalogue_target()
        if level not in built:
            built[ level ] = PowerDiagram( positions, weights = weights, boundaries = boundaries )
        pd = built[ level ]
        if weights is not None:
            pd.weights = weights
        return wait( pd.measures.value )
    return run


if __name__ == "__main__":
    import loom
    loom.catalogue.build( "sdot", provoke, levels = level_workloads )
