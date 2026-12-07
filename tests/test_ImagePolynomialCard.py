"""A 2D `Image` of degree 1 to 3 on the card ( `gpu/Density2D.cuh::DensImage1`, `imagep_edge`: Green on the rows, the prefix of a row a
polynomial in `v` held by its Bernstein coefficients ), `SplineGrid( degree = 3 )`, and images of any degree under a periodicity ( the
pixels repeated for the card: `PowerDiagram_Bsp._card_periodic_tiles` ).

The witnesses: the generic kernels at the card's weights ( masses, moments ), and the CPU's solve of the same problem ( a subprocess
on the CPU device )."""

from errand import test, skip


def _card():
    import loom
    return bool( getattr( loom.resolved_device(), "is_cuda_gpu", False ) )


def _host( x ):
    import numpy
    from loom.tensor.host import to_host
    return numpy.asarray( to_host( getattr( x, "raw", x ) ), dtype = float )


def _spec( deg, shape, seed ):
    """an image that is NOT aligned with anything: random knots on a box that is not the unit square, random Bernstein coefficients"""
    import numpy
    rng = numpy.random.default_rng( seed )
    lo, hi = numpy.array( [ -0.1, 0.05 ] ), numpy.array( [ 0.9, 1.3 ] )
    K = numpy.zeros( ( 2, max( shape ) + 1 ) )
    for a in range( 2 ):
        k = numpy.sort( numpy.concatenate( [ [ lo[ a ], hi[ a ] ], rng.uniform( lo[ a ], hi[ a ], shape[ a ] - 1 ) ] ) )
        K[ a, : shape[ a ] + 1 ] = k
        K[ a, shape[ a ] + 1: ] = k[ -1 ]
    v = rng.uniform( 0.2, 2.0, tuple( shape ) + ( ( deg + 1 ) ** 2, ) )
    return dict( values = v, pixel_frame = numpy.eye( 2 ), origin = numpy.zeros( 2 ), knots = K, degree = deg ), lo, hi


_CPU = """
import pickle, sys, numpy
from sdot import Image, OtProblem, Iterative, SumOfDiracs
d = pickle.load( open( sys.argv[ 1 ], "rb" ) )
img = Image( **d[ "img" ] )
plan = OtProblem( SumOfDiracs( d[ "pos" ] ), img, **d.get( "kw", {} ) ).solve( Iterative( **d[ "it" ] ) )
out = dict( weights = numpy.asarray( plan.weights ).reshape( -1 ), stats = dict( plan.stats ), cost = float( plan.cost ) )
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


if test( "the_card_integrates_a_2d_polynomial_image_as_the_generic_kernels" ):
    # the card's plan at its weights: its masses, barycentres and cost against the generic kernels' ( `use_card_cells = False` )
    import numpy
    from sdot import Image, OtProblem, Iterative, SumOfDiracs, PowerDiagram
    if not _card():
        skip( "the card's solve only exists on a CUDA device" )
    else:
        for deg in ( 1, 2, 3 ):
            spec, lo, hi = _spec( deg, [ 7, 5 ], 11 + deg )
            img = Image( **spec )
            n = 2000
            pos = numpy.random.default_rng( 3 ).uniform( lo + 0.01, hi - 0.01, size = ( n, 2 ) )
            plan = OtProblem( SumOfDiracs( pos ), img ).solve( Iterative( tol = 1e-13, continuation = "never", precision = "fp64", max_iter = 80 ) )
            assert plan.converged, plan.stats
            w = _host( plan.weights ).reshape( -1 )
            pd = PowerDiagram( pos, w, distribution = img, kernel_dtype = "FP64" )
            pd.use_card_cells = False
            mg = _host( pd.measures ).reshape( -1 )
            mass, first, second = ( _host( a ).reshape( n, -1 ).squeeze() for a in pd.moments )
            mc = _host( plan.cell_masses ).reshape( -1 )
            bc = _host( plan.barycenters ).reshape( n, 2 )
            cost = float( numpy.sum( second - 2 * ( pos * first ).sum( axis = 1 ) + ( pos ** 2 ).sum( axis = 1 ) * mass ) )
            em = numpy.abs( mc - mg ).max() / mg.max()
            eb = numpy.abs( bc - first / mass[ :, None ] ).max()
            ec = abs( float( _host( plan.cost ) ) / cost - 1 )
            print( f"  degree { deg }: { plan.stats[ 'nb_iter' ] } it; masses { em :.1e}, barycentres { eb :.1e}, cost { ec :.1e}" )
            assert em < 1e-12 and eb < 1e-12 and ec < 1e-12, ( deg, em, eb, ec )


if test( "the_card_solves_a_2d_polynomial_image_as_the_cpu" ):
    # the same plan as the CPU's: large pixels ( many cells per pixel ) and small ones ( many pixels per cell )
    import numpy
    from sdot import Image, OtProblem, Iterative, SumOfDiracs
    if not _card():
        skip( "the card's solve only exists on a CUDA device" )
    else:
        for deg, shape, n in ( ( 2, [ 4, 3 ], 3000 ), ( 3, [ 4, 3 ], 3000 ), ( 3, [ 40, 35 ], 300 ) ):
            spec, lo, hi = _spec( deg, shape, 5 + deg )
            pos = numpy.random.default_rng( 9 ).uniform( lo + 0.01, hi - 0.01, size = ( n, 2 ) )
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


if test( "a_cubic_spline_grid_solves_on_the_card" ):
    # `SplineGrid( degree = 3 )` ( `test_SplineGrid.py::solves` on the card ), 2D and 3D: the masses of the cells are the source's
    import numpy
    from sdot.distributions.SplineGrid import SplineGrid
    from sdot import OtProblem, SumOfDiracs, PowerDiagram, Iterative
    if not _card():
        skip( "the card's solve only exists on a CUDA device" )
    else:
        rng = numpy.random.default_rng( 4 )
        for d, shape, n in ( ( 2, ( 16, 12 ), 3000 ), ( 3, ( 6, 5, 4 ), 2000 ) ):
            x = numpy.stack( numpy.meshgrid( *[ ( numpy.arange( k ) + 0.5 ) / k for k in shape ], indexing = "ij" ), -1 )
            v = 0.2 + numpy.exp( -( ( x - 0.5 ) ** 2 ).sum( -1 ) / 0.05 )
            target = SplineGrid( v, degree = 3 )
            pos = rng.uniform( 0, 1, size = ( n, d ) ) * numpy.array( shape ) / max( shape )
            sol = OtProblem( SumOfDiracs( pos ), target ).solve( Iterative( precision = "fp64", tol = 1e-10 ) )   # ( the card's default is mixed )
            assert sol.converged, sol.stats
            pd = PowerDiagram( pos, _host( sol.weights ).reshape( -1 ), distribution = target.normalized_version(), kernel_dtype = "FP64" )
            pd.use_card_cells = False
            m = _host( pd.measures ).reshape( -1 )
            print( f"  { d }D: { sol.stats[ 'nb_iter' ] } it, mass error { numpy.abs( m - 1 / n ).max() * n :.1e} ( relative )" )
            assert numpy.abs( m - 1 / n ).max() < 1e-6 / n, ( d, numpy.abs( m - 1 / n ).max() * n )


if test( "a_periodic_image_solves_on_the_card_as_the_cpu" ):
    # translations of the image's box: the card repeats its pixels over the start box, the CPU moves the pieces ( `Periodic.h` );
    # degrees 0 and 3 in 2D, 0, 1 and 3 in 3D, any knots in 3D
    import numpy
    from sdot import Image, OtProblem, Iterative, SumOfDiracs
    if not _card():
        skip( "the card's solve only exists on a CUDA device" )
    else:
        rng = numpy.random.default_rng( 8 )
        for d, deg, shape, n in ( ( 2, 0, ( 16, 12 ), 2000 ), ( 2, 3, ( 6, 5 ), 2000 ), ( 3, 0, ( 6, 5, 4 ), 1500 ), ( 3, 1, ( 4, 3, 5 ), 1500 ),
                                  ( 3, 3, ( 3, 4, 3 ), 1500 ) ):
            v = rng.uniform( 0.3, 1.7, tuple( shape ) + ( ( ( deg + 1 ) ** d, ) if deg else () ) )
            spec = dict( values = v, degree = deg, pixel_frame = numpy.diag( 1.0 / numpy.array( shape ) ), origin = numpy.zeros( d ) )
            pos = rng.uniform( 0, 1, size = ( n, d ) )
            it = dict( tol = 1e-12, continuation = "never", precision = "fp64", max_iter = 80 )
            kw = dict( periodicity = [ True ] * d )
            plan = OtProblem( SumOfDiracs( pos ), Image( **spec ), **kw ).solve( Iterative( **it ) )
            cpu = _on_cpu( img = spec, pos = pos, it = it, kw = kw )
            w, wc = _host( plan.weights ).reshape( -1 ), cpu[ "weights" ]
            gap = numpy.abs( ( w - w.mean() ) - ( wc - wc.mean() ) ).max() / numpy.abs( wc - wc.mean() ).max()
            cgap = abs( float( _host( plan.cost ) ) / cpu[ "cost" ] - 1 )
            print( f"  { d }D degree { deg }, { shape }, { n } seeds: card { plan.stats[ 'nb_iter' ] } it, cpu { cpu[ 'stats' ][ 'nb_iter' ] } it; "
                   f"weights gap { gap :.1e}, cost gap { cgap :.1e}" )
            assert plan.converged and cpu[ "stats" ][ "status" ] == "converged", ( plan.stats, cpu[ "stats" ] )
            assert gap < 1e-8 and cgap < 1e-11, ( d, deg, gap, cgap )


if test( "the_card_refuses_a_periodic_image_it_can_not_repeat" ):
    # a sheared lattice ( columns shifted by half a period ): the box is a fundamental domain, the CPU solves it, the card says why not
    import numpy
    from sdot import Image, OtProblem, SumOfDiracs
    if not _card():
        skip( "the card's solve only exists on a CUDA device" )
    else:
        img = Image( numpy.random.default_rng( 1 ).uniform( 0.5, 1, ( 8, 8 ) ), pixel_frame = numpy.eye( 2 ) / 8 )
        try:
            OtProblem( SumOfDiracs( numpy.random.default_rng( 2 ).uniform( 0, 1, ( 50, 2 ) ) ), img, periodicity = [ [ 1.0, 0.5 ], [ 0.0, 1.0 ] ] ).solve()
            raise AssertionError( "not refused" )
        except NotImplementedError as e:
            print( "  refused:", str( e )[ :240 ] )
            assert "periodicity" in str( e ) and "translates its box" in str( e ), e
