"""A 2D `CodimMesh` ( segments ) on the card ( `gpu/DensCodim2D.cuh`: its envelope as a triangle mesh with the gaussian of the distance,
the blend's background, and the measure on M ), against the CPU: the masses that the CPU's kernels give at the card's weights, and the
CPU's own solve ( a subprocess on the CPU device )."""

from errand import test, skip


def _card():
    import loom
    return bool( getattr( loom.resolved_device(), "is_cuda_gpu", False ) )


def _host( x ):
    import numpy
    from loom.tensor.host import to_host
    return numpy.asarray( to_host( getattr( x, "raw", x ) ), dtype = float )


def _circle( k = 64, rho = None ):
    import numpy
    t = numpy.linspace( 0, 2 * numpy.pi, k + 1 )[ :-1 ]
    nodes = numpy.stack( [ 0.5 + 0.3 * numpy.cos( t ), 0.5 + 0.3 * numpy.sin( t ) ], 1 )
    sx = numpy.stack( [ numpy.arange( k ), ( numpy.arange( k ) + 1 ) % k ], 1 )
    return nodes, sx


_CPU = """
import pickle, sys, numpy
from sdot import OtProblem, Iterative, SumOfDiracs, PowerDiagram
from sdot.distributions.Mesh import Mesh
d = pickle.load( open( sys.argv[ 1 ], "rb" ) )
tgt = Mesh( d[ "nodes" ], d[ "sx" ], **d.get( "kw", {} ) )
out = {}
if d.get( "w" ) is not None:
    pd = PowerDiagram( d[ "pos" ], d[ "w" ], distribution = tgt.normalized_version(), kernel_dtype = "FP64" )
    out[ "measures" ] = numpy.asarray( pd.measures ).reshape( -1 )
    if d.get( "moments" ):
        out[ "moments" ] = [ numpy.asarray( a ) for a in pd.moments ]
if d.get( "it" ) is not None:
    plan = OtProblem( SumOfDiracs( d[ "pos" ] ), tgt ).solve( Iterative( **d[ "it" ] ) )
    out.update( weights = numpy.asarray( plan.weights ).reshape( -1 ), stats = dict( plan.stats ), cost = float( plan.cost ) )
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


if test( "the_card_solves_toward_a_circle_as_the_cpu" ):
    # seeds uniform in the box, a circle of 64 segments with a varying `rho`: the card's continuation ( smoothed + background ) down to
    # the measure; the CPU's kernels at the card's weights give each cell its mass, and the cost is the CPU's
    import numpy
    from sdot import OtProblem, Iterative, SumOfDiracs
    from sdot.distributions.Mesh import Mesh
    if not _card():
        skip( "the card's solve only exists on a CUDA device" )
    else:
        nodes, sx = _circle()
        rho = 1 + 0.5 * numpy.cos( 3 * numpy.arctan2( nodes[ :, 1 ] - 0.5, nodes[ :, 0 ] - 0.5 ) )
        # ( 4000 seeds: a constant `rho`, the matrix's `d2/codim` -- with this `rho` the CPU itself stagnates at 3.6e-5 )
        for n, r in ( ( 1000, rho ), ( 4000, None ) ):
            pos = numpy.random.default_rng( 0 ).uniform( 0, 1, ( n, 2 ) )
            it = dict( precision = "fp64" )
            kw = {} if r is None else dict( values = r )
            plan = OtProblem( SumOfDiracs( pos ), Mesh( nodes, sx, **kw ) ).solve( Iterative( **it ) )
            w = _host( plan.weights ).reshape( -1 )
            cpu = _on_cpu( nodes = nodes, sx = sx, kw = kw, pos = pos, w = w, it = it )
            em = numpy.abs( cpu[ "measures" ] * n - 1 ).max()
            mc = _host( plan.cell_masses ).reshape( -1 )
            ek = numpy.abs( mc - cpu[ "measures" ] ).max() * n
            cgap = abs( float( _host( plan.cost ) ) / cpu[ "cost" ] - 1 )
            print( f"  { n } seeds: card { plan.stats[ 'nb_iter' ] } it / { plan.stats.get( 'nb_continuation_steps' ) } stages, cpu "
                   f"{ cpu[ 'stats' ][ 'nb_iter' ] } it; cpu masses at the card's weights { em :.1e}, card vs cpu masses { ek :.1e}, cost gap { cgap :.1e}" )
            assert plan.stats[ "status" ] == "converged", plan.stats
            # ( `em`: the solve's tolerance, `tol_abs` 1e-8 per cell. `ek`: 1e-7 of a cell at 1000 seeds; at 4000 the card and the CPU
            #   are 2.1e-7 apart, and BOTH that far from the exact lengths ( rationals on the same doubles, `exp_carte3/codim_exact_check.py`,
            #   2026-12-06: cell 1966: the CPU 1.4e-7 off, the card 7.8e-8 ): the solution has bisectors crossing a segment at 1e-6 rad, whose
            #   crossing no double arithmetic places better than `eps / sin` -- a floor of the problem, not of the card )
            assert em < 1e-4 and ek < ( 1e-7 if n <= 1000 else 5e-7 ) and cgap < 1e-6, ( em, ek, cgap )


if test( "a_smoothed_stage_on_the_card_is_the_cpus" ):
    # `smoothed = True`: the smoothed density at its width as the target ( a stage of the continuation, unnormalized ), solved by both:
    # the same weights
    import numpy
    from sdot import OtProblem, Iterative, SumOfDiracs
    from sdot.distributions.CodimMesh import CodimMesh
    if not _card():
        skip( "the card's solve only exists on a CUDA device" )
    else:
        nodes, sx = _circle( 40 )
        n = 2000
        pos = numpy.random.default_rng( 1 ).uniform( 0.1, 0.9, ( n, 2 ) )
        kw = dict( width = 0.05, smoothed = True )
        it = dict( precision = "fp64", tol = 1e-11, continuation = "never" )
        plan = OtProblem( SumOfDiracs( pos ), CodimMesh( nodes, sx, **kw ) ).solve( Iterative( **it ) )
        assert plan.converged, plan.stats
        w = _host( plan.weights ).reshape( -1 )
        cpu = _on_cpu( nodes = nodes, sx = sx, kw = kw, pos = pos, w = w, it = it, moments = True )
        wc = cpu[ "weights" ]
        gap = numpy.abs( ( w - w.mean() ) - ( wc - wc.mean() ) ).max() / numpy.abs( wc - wc.mean() ).max()
        em = numpy.abs( _host( plan.cell_masses ).reshape( -1 ) - cpu[ "measures" ] ).max() * n
        cgap = abs( float( _host( plan.cost ) ) / cpu[ "cost" ] - 1 )
        print( f"  card { plan.stats[ 'nb_iter' ] } it, cpu { cpu[ 'stats' ][ 'nb_iter' ] } it; weights gap { gap :.1e}, masses { em :.1e}, cost { cgap :.1e}" )
        assert gap < 1e-8 and em < 1e-11 and cgap < 1e-10, ( gap, em, cgap )


def _torus( nu = 24, nv = 12, R = 0.3, r = 0.1 ):
    import numpy
    u, v = numpy.meshgrid( numpy.linspace( 0, 2 * numpy.pi, nu + 1 )[ :-1 ], numpy.linspace( 0, 2 * numpy.pi, nv + 1 )[ :-1 ], indexing = "ij" )
    nodes = numpy.stack( [ 0.5 + ( R + r * numpy.cos( v ) ) * numpy.cos( u ), 0.5 + ( R + r * numpy.cos( v ) ) * numpy.sin( u ), 0.5 + r * numpy.sin( v ) ], -1 ).reshape( -1, 3 )
    tri = []
    for i in range( nu ):
        for j in range( nv ):
            a, b, c, e = i * nv + j, ( ( i + 1 ) % nu ) * nv + j, ( ( i + 1 ) % nu ) * nv + ( j + 1 ) % nv, i * nv + ( j + 1 ) % nv
            tri += [ [ a, b, c ], [ a, c, e ] ]
    return nodes, numpy.array( tri )


if test( "the_card_solves_toward_a_3d_codim_mesh_as_the_cpu" ):
    # 3D: a torus ( surfaces, `DensCodim3D.cuh`: the envelope's tetrahedra with their own rule, the triangles of M clipped by the cells )
    # and a circle ( lines in 3D ): the CPU's kernels at the card's weights give each cell its mass, the cost is the CPU's
    import numpy
    from sdot import OtProblem, Iterative, SumOfDiracs
    from sdot.distributions.Mesh import Mesh
    if not _card():
        skip( "the card's solve only exists on a CUDA device" )
    else:
        t = numpy.linspace( 0, 2 * numpy.pi, 49 )[ :-1 ]
        circle = ( numpy.stack( [ 0.5 + 0.3 * numpy.cos( t ), 0.5 + 0.3 * numpy.sin( t ), 0.5 + 0.05 * numpy.sin( 3 * t ) ], 1 ),
                   numpy.stack( [ numpy.arange( 48 ), ( numpy.arange( 48 ) + 1 ) % 48 ], 1 ) )
        for name, ( nodes, sx ), n in ( ( "torus", _torus(), 2000 ), ( "circle", circle, 500 ) ):
            pos = numpy.random.default_rng( 0 ).uniform( 0, 1, ( n, 3 ) )
            it = dict( precision = "fp64" )
            plan = OtProblem( SumOfDiracs( pos ), Mesh( nodes, sx ) ).solve( Iterative( **it ) )
            w = _host( plan.weights ).reshape( -1 )
            cpu = _on_cpu( nodes = nodes, sx = sx, pos = pos, w = w, it = it )
            em = numpy.abs( cpu[ "measures" ] * n - 1 ).max()
            ek = numpy.abs( _host( plan.cell_masses ).reshape( -1 ) - cpu[ "measures" ] ).max() * n
            cgap = abs( float( _host( plan.cost ) ) / cpu[ "cost" ] - 1 )
            print( f"  { name }, { n } seeds: card { plan.stats[ 'nb_iter' ] } it / { plan.stats.get( 'nb_continuation_steps' ) } stages, cpu "
                   f"{ cpu[ 'stats' ][ 'nb_iter' ] } it; cpu masses at the card's weights { em :.1e}, card vs cpu masses { ek :.1e}, cost gap { cgap :.1e}" )
            assert plan.stats[ "status" ] == "converged", plan.stats
            assert em < 1e-4 and ek < 1e-7 and cgap < 1e-6, ( name, em, ek, cgap )
