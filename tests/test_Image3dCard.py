"""A 3D `Image` on the card ( `gpu/DensImage3D.cuh`: its pixels as the elements of `Density3D.cuh::elem3_cell`, degree 0 to 3 ).

The witnesses: the generic kernels at the card's weights ( masses, moments ), the CPU's laplacian at those weights, the CPU's
solve of the same problem ( a subprocess on the CPU device ), and the finite differences of the plan."""

from errand import test, skip


def _card():
    import loom
    return bool( getattr( loom.resolved_device(), "is_cuda_gpu", False ) )


def _host( x ):
    import numpy
    from loom.tensor.host import to_host
    return numpy.asarray( to_host( getattr( x, "raw", x ) ), dtype = float )


def _spec( deg, shape, seed, zeros = 0.1, uniform = False ):
    """an image that is NOT aligned with anything: random knots ( or uniform ones ) on a box that is not the unit cube, random
    values with some zero pixels; `( kwargs of Image, lo, hi )`"""
    import numpy
    rng = numpy.random.default_rng( seed )
    lo, hi = numpy.array( [ -0.1, 0.05, 0.2 ] ), numpy.array( [ 0.9, 1.3, 1.1 ] )
    K = numpy.zeros( ( 3, max( shape ) + 1 ) )
    for a in range( 3 ):
        k = numpy.linspace( lo[ a ], hi[ a ], shape[ a ] + 1 ) if uniform else \
            numpy.sort( numpy.concatenate( [ [ lo[ a ], hi[ a ] ], rng.uniform( lo[ a ], hi[ a ], shape[ a ] - 1 ) ] ) )
        K[ a, : shape[ a ] + 1 ] = k
        K[ a, shape[ a ] + 1: ] = k[ -1 ]
    v = rng.uniform( 0.2, 2.0, tuple( shape ) + ( ( ( deg + 1 ) ** 3, ) if deg else () ) )
    v[ rng.uniform( 0, 1, shape ) < zeros ] = 0
    return dict( values = v, pixel_frame = numpy.eye( 3 ), origin = numpy.zeros( 3 ), knots = K, degree = deg ), lo, hi


_CPU = """
import pickle, sys, numpy
from sdot import Image, OtProblem, Iterative, SumOfDiracs, PowerDiagram
d = pickle.load( open( sys.argv[ 1 ], "rb" ) )
img = Image( **d[ "img" ] )
out = {}
if d.get( "it" ) is not None:
    plan = OtProblem( SumOfDiracs( d[ "pos" ] ), img ).solve( Iterative( **d[ "it" ] ) )
    out = dict( weights = numpy.asarray( plan.weights ).reshape( -1 ), stats = dict( plan.stats ), cost = float( plan.cost ),
                bary = numpy.asarray( plan.barycenters ) )
if d.get( "w" ) is not None:
    pd = PowerDiagram( d[ "pos" ], d[ "w" ], distribution = img, kernel_dtype = "FP64" )
    out[ "lap_x" ] = numpy.asarray( pd.laplacian_solve( d[ "rhs" ], linear_solver = "cholesky" ) ).reshape( -1 )
pickle.dump( out, open( sys.argv[ 2 ], "wb" ) )
"""


def _on_cpu( **d ):
    import os, pickle, subprocess, sys, tempfile
    with tempfile.TemporaryDirectory() as tmp:
        fi, fo = os.path.join( tmp, "in.pkl" ), os.path.join( tmp, "out.pkl" )
        pickle.dump( d, open( fi, "wb" ) )
        env = dict( os.environ, LOOM_DEVICE = "cpu", JAX_PLATFORMS = "cpu" )
        r = subprocess.run( [ sys.executable, "-c", _CPU, fi, fo ], env = env, capture_output = True, text = True )
        assert r.returncode == 0, r.stdout[ -3000: ] + r.stderr[ -3000: ]
        return pickle.load( open( fo, "rb" ) )


def _integrals_and_facets( deg ):
    """the card's plan at its weights against the generic kernels ( masses, barycentres, cost ) and the card's laplacian against
    the CPU's ( the same exact solve: `cholesky` )"""
    import numpy
    from sdot import Image, OtProblem, Iterative, SumOfDiracs, PowerDiagram
    spec, lo, hi = _spec( deg, [ 7, 5, 6 ], 11 + deg )
    img = Image( **spec )
    n = 1500
    pos = numpy.random.default_rng( 3 ).uniform( lo + 0.01, hi - 0.01, size = ( n, 3 ) )
    plan = OtProblem( SumOfDiracs( pos ), img ).solve( Iterative( tol = 1e-13, continuation = "never", precision = "fp64", max_iter = 80 ) )
    assert plan.converged, plan.stats
    w = _host( plan.weights ).reshape( -1 )
    pd = PowerDiagram( pos, w, distribution = img, kernel_dtype = "FP64" )
    pd.use_card_cells = False
    mg = _host( pd.measures ).reshape( -1 )
    mass, first, second = ( _host( a ).reshape( n, -1 ).squeeze() for a in pd.moments )
    mc = _host( plan.cell_masses ).reshape( -1 )
    bc = _host( plan.barycenters ).reshape( n, 3 )
    cost = float( numpy.sum( second - 2 * ( pos * first ).sum( axis = 1 ) + ( pos ** 2 ).sum( axis = 1 ) * mass ) )
    em = numpy.abs( mc - mg ).max() / mg.max()
    eb = numpy.abs( bc - first / mass[ :, None ] ).max()
    ec = abs( float( _host( plan.cost ) ) / cost - 1 )
    rhs = numpy.random.default_rng( 7 ).standard_normal( n )
    rhs -= rhs.mean()
    xc = _host( PowerDiagram( pos, w, distribution = img, kernel_dtype = "FP64" ).laplacian_solve( rhs, linear_solver = "cholesky" ) ).reshape( -1 )
    xr = _on_cpu( img = spec, pos = pos, w = w, rhs = rhs )[ "lap_x" ]
    el = numpy.abs( ( xc - xc.mean() ) - ( xr - xr.mean() ) ).max() / numpy.abs( xr - xr.mean() ).max()
    print( f"  degree { deg }: { plan.stats[ 'nb_iter' ] } it; masses { em :.1e}, barycentres { eb :.1e}, cost { ec :.1e}, laplacian { el :.1e}" )
    assert em < 1e-12 and eb < 1e-12 and ec < 1e-12 and el < 1e-10, ( em, eb, ec, el )


if test( "the_card_integrates_a_3d_image_as_the_generic_kernels" ):
    if not _card():
        skip( "the card's solve only exists on a CUDA device" )
    else:
        _integrals_and_facets( 0 )


if test( "the_card_integrates_a_3d_image_of_degree_1_as_the_generic_kernels" ):
    if not _card():
        skip( "the card's solve only exists on a CUDA device" )
    else:
        _integrals_and_facets( 1 )


if test( "the_card_integrates_a_3d_image_of_degree_2_and_3_as_the_generic_kernels" ):
    # ( `DensImage3D.cuh::TensorPoly3`: the CPU's exact rule at degree `3 P`, two more for the moments )
    if not _card():
        skip( "the card's solve only exists on a CUDA device" )
    else:
        _integrals_and_facets( 2 )
        _integrals_and_facets( 3 )


if test( "the_card_solves_a_3d_image_as_the_cpu" ):
    # the same plan as the CPU's, degree 0 and 1, an image of large pixels ( many cells per pixel ) and one of small ones ( many
    # pixels per cell )
    import numpy
    from sdot import Image, OtProblem, Iterative, SumOfDiracs
    if not _card():
        skip( "the card's solve only exists on a CUDA device" )
    else:
        for deg, shape, n in ( ( 0, [ 4, 3, 5 ], 3000 ), ( 0, [ 24, 20, 22 ], 300 ), ( 1, [ 4, 3, 5 ], 3000 ), ( 1, [ 16, 14, 15 ], 300 ),
                               ( 3, [ 4, 3, 5 ], 3000 ), ( 3, [ 12, 10, 11 ], 300 ) ):
            spec, lo, hi = _spec( deg, shape, 5 + deg, zeros = 0.0 )
            pos = numpy.random.default_rng( 9 ).uniform( lo + 0.01, hi - 0.01, size = ( n, 3 ) )
            it = dict( tol = 1e-12, continuation = "never", precision = "fp64", max_iter = 80 )
            plan = OtProblem( SumOfDiracs( pos ), Image( **spec ) ).solve( Iterative( **it ) )
            cpu = _on_cpu( img = spec, pos = pos, it = it )
            w, wc = _host( plan.weights ).reshape( -1 ), cpu[ "weights" ]
            gap = numpy.abs( ( w - w.mean() ) - ( wc - wc.mean() ) ).max() / numpy.abs( wc - wc.mean() ).max()
            cgap = abs( float( _host( plan.cost ) ) / cpu[ "cost" ] - 1 )
            print( f"  degree { deg }, { shape }, { n } seeds: card { plan.stats[ 'nb_iter' ] } it, cpu { cpu[ 'stats' ][ 'nb_iter' ] } it; "
                   f"weights gap { gap :.1e}, cost gap { cgap :.1e}" )
            assert plan.converged and cpu[ "stats" ][ "status" ] == "converged", ( plan.stats, cpu[ "stats" ] )
            assert gap < 1e-8 and cgap < 1e-11, ( gap, cgap )


if test( "the_width_continuation_of_a_3d_image_on_the_card_is_the_cpus" ):
    # `continuation = "always"`: the image blurred on the card by the CPU's filter ( `DensityHost3D.cuh` ), the same stages
    import numpy
    from sdot import Image, OtProblem, Iterative, SumOfDiracs
    if not _card():
        skip( "the card's solve only exists on a CUDA device" )
    else:
        spec, lo, hi = _spec( 0, [ 20, 18, 16 ], 21, zeros = 0.3, uniform = True )
        n = 2000
        pos = numpy.random.default_rng( 4 ).uniform( lo + 0.01, hi - 0.01, size = ( n, 3 ) )
        it = dict( tol = 1e-12, continuation = "always", precision = "fp64", max_iter = 100 )
        plan = OtProblem( SumOfDiracs( pos ), Image( **spec ) ).solve( Iterative( **it ) )
        cpu = _on_cpu( img = spec, pos = pos, it = it )
        w, wc = _host( plan.weights ).reshape( -1 ), cpu[ "weights" ]
        gap = numpy.abs( ( w - w.mean() ) - ( wc - wc.mean() ) ).max() / numpy.abs( wc - wc.mean() ).max()
        st, cs = plan.stats, cpu[ "stats" ]
        print( f"  card { st[ 'nb_continuation_steps' ] } stages / { st[ 'nb_iter' ] } it, cpu { cs[ 'nb_continuation_steps' ] } stages / "
               f"{ cs[ 'nb_iter' ] } it; weights gap { gap :.1e}" )
        assert plan.converged and cs[ "status" ] == "converged", ( st, cs )
        assert st[ "nb_continuation_steps" ] >= 2 and st[ "nb_continuation_steps" ] == cs[ "nb_continuation_steps" ], ( st, cs )
        assert gap < 1e-8, gap


if test( "the_plan_of_a_3d_image_on_the_card_derives" ):
    # the implicit derivatives ( the card's laplacian ) of the weights, the cost and the barycentres with respect to the seeds and to
    # the image's values, against finite differences
    import numpy
    from loom.testing import check_grad
    from sdot import Image, OtProblem, Iterative, SumOfDiracs
    if not _card():
        skip( "the card's solve only exists on a CUDA device" )
    else:
        tight = dict( eps = 1e-6, rtol = 1e-5, atol = 1e-9 )
        settings = Iterative( tol = 1e-13, max_iter = 100, continuation = "never", precision = "fp64" )
        for deg in ( 0, 1, 3 ):
            spec, lo, hi = _spec( deg, [ 3, 4, 3 ], 31 + deg, zeros = 0.0 )
            pos = numpy.random.default_rng( 2 ).uniform( lo + 0.05, hi - 0.05, size = ( 30, 3 ) )
            img = lambda v: Image( **dict( spec, values = v ) )
            for output in ( "weights", "cost", "barycenters" ):
                check_grad( lambda p, v: getattr( OtProblem( SumOfDiracs( p ), img( v ) ).solve( settings ), output ), pos, spec[ "values" ],
                            seed = 60 + deg, **tight )
