"""THE DIRACS OF A GRID ON THE CARD ( `gpu/GridNewton2D.cuh`, `SdotPlanNd._build_grid_card` ): the dedicated solver's port, taken by
default on a CUDA device. The references: the CPU's dedicated solver on the same problem ( a subprocess on `LOOM_DEVICE=cpu`: one
process has one device ), and the card's generic Newton on the positions of the same diracs ( `grid_solver = "cells"`: on the
card, the grid goes to its positions ) for the densities it integrates.

The images: constant pixels, and their bilinear interpolations ( `SplineGrid( degree = 1, interpolate = True )`, an `Image( degree =
1 )` ) -- the stripes of contrast 10 are a hard case for constant pixels ( coarse to fine fails, on the CPU as here ), not for their
interpolation.

    errand run --env lmo-jax --gpus 1 'sdot-ffi/tests/test_SumOfDiracsOnAGrid_card.py::*'
"""

from errand import test


def _host( x ):
    import numpy
    from loom.tensor.host import to_host
    return numpy.asarray( to_host( getattr( x, "value", x ) ), dtype = float )


def _on_card():
    import loom
    from errand import skip
    if not getattr( loom.resolved_device(), "is_cuda_gpu", False ):
        skip( "the card's grid solver only exists on a CUDA device" )


def _grid_masses( N ):
    import numpy
    u = ( numpy.arange( N ) + 0.5 ) / N
    X, Y = numpy.meshgrid( u, u, indexing = "ij" )
    m = numpy.exp( -( ( X - 0.35 ) ** 2 + ( Y - 0.6 ) ** 2 ) / 0.08 ) + 0.3
    return m.ravel() / m.sum()


def _targets():
    import numpy
    from sdot.distributions.Box import Box
    from sdot.distributions.Image import Image
    from sdot.distributions.SplineGrid import SplineGrid
    from sdot.distributions.SumOfGaussians import SumOfGaussians
    x, y = ( numpy.arange( 40 ) + 0.5 ) / 40, ( numpy.arange( 24 ) + 0.5 ) / 24
    u = ( numpy.arange( 24 ) + 0.5 ) / 24
    smooth = 1 + 0.5 * numpy.sin( 5 * u[ :, None ] ) * numpy.cos( 3 * u[ None, : ] )
    stripes = 1 + 9.0 * ( numpy.add.outer( numpy.arange( 64 ), numpy.arange( 64 ) ) % 7 < 3 )
    return ( ( "uniform density", lambda: Box( [ 0.0, 0.0 ], [ 1.0, 1.0 ] ) ),
             ( "image", lambda: Image( values = smooth ) ),
             ( "image", lambda: Image( values = 1 + 0.6 * numpy.cos( 4 * x[ :, None ] + 2 * y[ None, : ] ), frame = [ 1.0, 1.0 ] ) ),
             # ( pixels on the edges of the cells: 64 x 64 on a 64 x 64 grid, a contrast of 10 )
             ( "image stripes", lambda: Image( values = stripes ) ),
             ( "image of degree 1", lambda: SplineGrid( smooth, degree = 1, interpolate = True ) ),
             ( "image of degree 1 stripes", lambda: SplineGrid( stripes, degree = 1, interpolate = True ) ),
             ( "gaussians", lambda: SumOfGaussians( numpy.array( [ [ 0.3, 0.4 ], [ 0.7, 0.6 ] ] ), numpy.array( [ 0.2, 0.25 ] ),
                                                    weights = numpy.array( [ 1.0, 0.7 ] ), support_box = ( [ 0.0, 0.0 ], [ 1.0, 1.0 ] ) ) ),
             ( "gaussians", lambda: SumOfGaussians( numpy.array( [ [ 0.5, 0.5 ] ] ), numpy.array( [ 0.08 ] ), support_box = ( [ 0.0, 0.0 ], [ 1.0, 1.0 ] ) ) ) )


if test( "the_card_solves_the_grid_as_the_generic_newton" ):
    import numpy
    from sdot.distributions.SumOfDiracsOnAGrid import SumOfDiracsOnAGrid
    from sdot.OtProblem import Iterative, OtProblem, Tuning
    _on_card()
    m = _grid_masses( 64 )
    for kind, target in _targets():
        if "degree 1" in kind:
            continue                                     # ( the card's generic Newton does not integrate a polynomial image )
        ref = OtProblem( SumOfDiracsOnAGrid( ( 64, 64 ), weights = m ), target() ).solve( Iterative( tol = 1e-12, tuning = Tuning( grid_solver = "cells" ) ) )
        assert ref.converged and "grid_solver" not in ref.stats, ( kind, ref.stats )
        # ( the stripes of contrast 10: coarse to fine from 32 fails on the CPU's dedicated solver as here, the same iterations )
        for n0 in ( ( 64, ) if "stripes" in kind else ( 64, 32 ) ):
            p = OtProblem( SumOfDiracsOnAGrid( ( 64, 64 ), weights = m ), target() ).solve( Iterative( tol = 1e-12, tuning = Tuning( grid_n0 = n0 ) ) )
            assert p.converged and p.stats[ "grid_solver" ] == f"dedicated card ( { kind.replace( " stripes", "" ) } )", ( kind, p.stats )
            w, wr = _host( p.weights ), _host( ref.weights )
            assert numpy.allclose( w - w[ 0 ], wr - wr[ 0 ], atol = 1e-9 ), ( kind, n0, numpy.abs( ( w - w[ 0 ] ) - ( wr - wr[ 0 ] ) ).max() )
            assert numpy.allclose( _host( p.cell_masses ), _host( ref.cell_masses ), atol = 1e-11 ), ( kind, n0 )
            assert numpy.allclose( _host( p.barycenters ), _host( ref.barycenters ), atol = 1e-8 ), ( kind, n0, numpy.abs( _host( p.barycenters ) - _host( ref.barycenters ) ).max() )
            assert numpy.isclose( float( _host( p.cost ) ), float( _host( ref.cost ) ), rtol = 1e-8 ), ( kind, n0 )

if test( "the_card_grid_solver_takes_any_N" ):
    import numpy
    from sdot.distributions.SumOfDiracsOnAGrid import SumOfDiracsOnAGrid
    from sdot.OtProblem import Iterative, OtProblem, Tuning
    _on_card()
    # N not a power of two: the tents of odd sizes, coarse levels of odd sizes ( 75 -> 38 -> 19 ), against the generic Newton
    for N in ( 40, 75 ):
        m = _grid_masses( N )
        for kind, target in _targets():
            if "degree 1" in kind or "stripes" in kind:
                continue
            ref = OtProblem( SumOfDiracsOnAGrid( ( N, N ), weights = m ), target() ).solve( Iterative( tol = 1e-12, tuning = Tuning( grid_solver = "cells" ) ) )
            for n0 in ( N, 32 ):
                p = OtProblem( SumOfDiracsOnAGrid( ( N, N ), weights = m ), target() ).solve( Iterative( tol = 1e-12, tuning = Tuning( grid_n0 = n0 ) ) )
                assert p.converged and p.stats[ "grid_solver" ].startswith( "dedicated card" ), ( N, kind, p.stats )
                w, wr = _host( p.weights ), _host( ref.weights )
                assert numpy.allclose( w - w[ 0 ], wr - wr[ 0 ], atol = 1e-9 ), ( N, kind, n0, numpy.abs( ( w - w[ 0 ] ) - ( wr - wr[ 0 ] ) ).max() )
                assert numpy.allclose( _host( p.cell_masses ), _host( ref.cell_masses ), atol = 1e-11 ), ( N, kind, n0 )

if test( "the_card_grid_solver_takes_rectangles" ):
    import numpy
    from sdot.distributions.Image import Image
    from sdot.distributions.SumOfGaussians import SumOfGaussians
    from sdot.distributions.SumOfDiracsOnAGrid import SumOfDiracsOnAGrid
    from sdot.OtProblem import Iterative, OtProblem, Tuning
    _on_card()
    # Na x Nb, any sizes ( sides under 32, a row ): coarse levels of ceil( n / 2^l ) cells over the same box ( odd counts: cells
    # past the box, seeds outside it ); against the generic Newton on the positions
    for shape in ( ( 40, 75 ), ( 75, 40 ), ( 7, 50 ), ( 1, 24 ), ( 3, 3 ) ):
        L = numpy.array( shape, dtype = float ) / max( shape )      # ( the box of the grid: its longest side 1 )
        u, v = ( numpy.arange( 24 ) + 0.5 ) / 24, ( numpy.arange( 17 ) + 0.5 ) / 17
        targets = ( ( "image", lambda: Image( values = 1 + 0.5 * numpy.sin( 5 * u[ :, None ] ) * numpy.cos( 3 * v[ None, : ] ), frame = L ) ),
                    ( "gaussians", lambda: SumOfGaussians( numpy.array( [ [ 0.3, 0.4 ], [ 0.7, 0.6 ] ] ) * L, numpy.array( [ 0.2, 0.25 ] ),
                                                           weights = numpy.array( [ 1.0, 0.7 ] ), support_box = ( [ 0.0, 0.0 ], L ) ) ) )
        a, b = numpy.meshgrid( ( numpy.arange( shape[ 0 ] ) + 0.5 ) / shape[ 0 ], ( numpy.arange( shape[ 1 ] ) + 0.5 ) / shape[ 1 ], indexing = "ij" )
        m = ( numpy.exp( -( ( a - 0.35 ) ** 2 + ( b - 0.6 ) ** 2 ) / 0.08 ) + 0.3 ).ravel()
        m /= m.sum()
        for kind, target in targets:
            ref = OtProblem( SumOfDiracsOnAGrid( shape, weights = m ), target() ).solve( Iterative( tol = 1e-12, tuning = Tuning( grid_solver = "cells" ) ) )
            p = OtProblem( SumOfDiracsOnAGrid( shape, weights = m ), target() ).solve( Iterative( tol = 1e-12, tuning = Tuning( grid_n0 = 32 ) ) )
            assert p.converged and p.stats[ "grid_solver" ] == f"dedicated card ( { kind } )", ( shape, p.stats )
            w, wr = _host( p.weights ), _host( ref.weights )
            assert numpy.allclose( w - w[ 0 ], wr - wr[ 0 ], atol = 1e-9 ), ( shape, kind, numpy.abs( ( w - w[ 0 ] ) - ( wr - wr[ 0 ] ) ).max() )
            assert numpy.allclose( _host( p.cell_masses ), _host( ref.cell_masses ), atol = 1e-11 ), ( shape, kind )
            assert numpy.allclose( _host( p.barycenters ), _host( ref.barycenters ), atol = 1e-8 ), ( shape, kind )

_CPU_SOLVE = """
import pickle, sys, numpy
sys.path.insert( 0, sys.argv[ 3 ] )
from test_SumOfDiracsOnAGrid_card import _targets, _grid_masses
from sdot.distributions.SumOfDiracsOnAGrid import SumOfDiracsOnAGrid
from sdot.OtProblem import Iterative, OtProblem, Tuning
res = []
for q, n0 in pickle.load( open( sys.argv[ 1 ], "rb" ) ):
    p = OtProblem( SumOfDiracsOnAGrid( ( 64, 64 ), weights = _grid_masses( 64 ) ), _targets()[ q ][ 1 ]() ).solve(
        Iterative( tol = 1e-12, on_failure = "ignore", tuning = Tuning( grid_solver = "dedicated", grid_n0 = n0 ) ) )
    res.append( dict( weights = numpy.asarray( p.weights ).reshape( -1 ), masses = numpy.asarray( p.cell_masses ).reshape( -1 ),
                      bary = numpy.asarray( p.barycenters ), cost = float( p.cost ), stats = p.stats ) )
pickle.dump( res, open( sys.argv[ 2 ], "wb" ) )
"""


def _cpu_solves( cases ):
    """the CPU's dedicated solves of `cases` ( `( target index, n0 )` ), in a subprocess on the CPU device"""
    import os, pickle, subprocess, sys, tempfile
    with tempfile.TemporaryDirectory() as tmp:
        fi, fo = os.path.join( tmp, "in.pkl" ), os.path.join( tmp, "out.pkl" )
        pickle.dump( cases, open( fi, "wb" ) )
        env = dict( os.environ, LOOM_DEVICE = "cpu", JAX_PLATFORMS = "cpu" )
        r = subprocess.run( [ sys.executable, "-c", _CPU_SOLVE, fi, fo, os.path.dirname( os.path.abspath( __file__ ) ) ], env = env,
                            capture_output = True, text = True )
        assert r.returncode == 0, r.stdout[ -3000: ] + r.stderr[ -3000: ]
        return pickle.load( open( fo, "rb" ) )


if test( "the_card_solves_the_grid_as_the_cpu" ):
    import numpy
    from sdot.distributions.SumOfDiracsOnAGrid import SumOfDiracsOnAGrid
    from sdot.OtProblem import Iterative, OtProblem, Tuning
    _on_card()
    m = _grid_masses( 64 )
    targets = _targets()
    # ( the stripes, constant or interpolated: their contrast is at the scale of the cells, coarse to fine from 32 fails on both sides )
    cases = [ ( q, n0 ) for q, ( kind, _ ) in enumerate( targets ) for n0 in ( 64, 32 ) if not ( "stripes" in kind and n0 == 32 ) ]
    cpu = _cpu_solves( cases )
    for ( q, n0 ), c in zip( cases, cpu ):
        kind, target = targets[ q ]
        p = OtProblem( SumOfDiracsOnAGrid( ( 64, 64 ), weights = m ), target() ).solve( Iterative( tol = 1e-12, tuning = Tuning( grid_n0 = n0 ) ) )
        st, cs = p.stats, c[ "stats" ]
        print( f"  { kind }, n0 = { n0 }: card { st[ 'nb_iter' ] } its / { st[ 'nb_diag' ] } diagrams / { st[ 'lin_nb_iter' ] } CG, "
               f"cpu { cs[ 'nb_iter' ] } / { cs[ 'nb_diag' ] } / { cs[ 'lin_nb_iter' ] } ( { cs[ 'grid_solver' ] } )" )
        assert p.converged and cs[ "status" ] == "converged", ( kind, n0, st[ "status" ], cs[ "status" ] )
        w = _host( p.weights )
        assert numpy.allclose( w - w[ 0 ], c[ "weights" ] - c[ "weights" ][ 0 ], atol = 1e-9 ), ( kind, n0, numpy.abs( ( w - w[ 0 ] ) - ( c[ "weights" ] - c[ "weights" ][ 0 ] ) ).max() )
        assert numpy.allclose( _host( p.cell_masses ), c[ "masses" ], atol = 1e-11 ), ( kind, n0 )
        assert numpy.allclose( _host( p.barycenters ), c[ "bary" ], atol = 1e-8 ), ( kind, n0, numpy.abs( _host( p.barycenters ) - c[ "bary" ] ).max() )
        # ( gaussians: the CPU's moments are a quadrature, the card's closed forms )
        assert numpy.isclose( float( _host( p.cost ) ), c[ "cost" ], rtol = 1e-6 if kind == "gaussians" else 1e-9 ), ( kind, n0, float( _host( p.cost ) ), c[ "cost" ] )

if test( "the_card_grid_solver_starts_from_given_weights" ):
    import numpy
    from sdot.distributions.Image import Image
    from sdot.distributions.SumOfDiracsOnAGrid import SumOfDiracsOnAGrid
    from sdot.OtProblem import Iterative, OtProblem
    _on_card()
    m = _grid_masses( 64 )
    target = _targets()[ 1 ][ 1 ]
    p = OtProblem( SumOfDiracsOnAGrid( ( 64, 64 ), weights = m ), target() ).solve( Iterative( tol = 1e-12 ) )
    q = OtProblem( SumOfDiracsOnAGrid( ( 64, 64 ), weights = m ), target() ).solve( Iterative( tol = 1e-12, weights0 = _host( p.weights ) ) )
    assert q.converged and q.stats[ "nb_iter" ] <= 1 and q.stats[ "nb_continuation_steps" ] == 1, q.stats
    assert numpy.allclose( _host( q.weights ), _host( p.weights ), atol = 1e-10 )

if test( "the_card_grid_solver_on_a_large_grid" ):
    import numpy
    from sdot.distributions.SumOfDiracsOnAGrid import SumOfDiracsOnAGrid
    from sdot.OtProblem import Iterative, OtProblem, Tuning
    _on_card()
    # coarse to fine from 64 up to 512, every density; the masses reached ( relative )
    m = _grid_masses( 512 )
    for kind, target in _targets():
        if "stripes" in kind:
            continue
        p = OtProblem( SumOfDiracsOnAGrid( ( 512, 512 ), weights = m ), target() ).solve( Iterative( tol = 0.0, tuning = Tuning( mass_rtol = 1e-9 ) ) )
        assert p.converged and p.stats[ "grid_solver" ] == f"dedicated card ( { kind.replace( " stripes", "" ) } )", ( kind, p.stats )
        cm = _host( p.cell_masses )
        assert numpy.abs( cm / cm.sum() - m ).max() <= 1e-8 * m.max(), ( kind, numpy.abs( cm / cm.sum() - m ).max() )

if test( "what_the_card_grid_solver_does_not_take_goes_to_the_positions" ):
    import numpy
    from sdot.distributions.Box import Box
    from sdot.distributions.Image import Image
    from sdot.distributions.SumOfDiracsOnAGrid import SumOfDiracsOnAGrid
    from sdot.OtProblem import Iterative, OtProblem
    _on_card()
    # a target that is not on the box of the grid
    p = OtProblem( SumOfDiracsOnAGrid( ( 32, 32 ), frame = [ 0.5, 0.5 ] ), Box( [ 0.0, 0.0 ], [ 1.0, 1.0 ] ) ).solve( Iterative( tol = 1e-10 ) )
    assert p.converged and "grid_solver" not in p.stats, p.stats


if test( "the_card_grid_solver_takes_sharp_targets" ):
    import numpy
    from sdot.OtProblem import OtProblem, Iterative, Tuning
    from sdot.distributions.Image import Image
    from sdot.distributions.SumOfDiracsOnAGrid import SumOfDiracsOnAGrid
    _on_card()
    # ( `test_SumOfDiracsOnAGrid.py`: thin rings on a dark background, the diracs and the image a fraction of a pixel apart )
    N = 128
    h = 1 / N
    def rings( x, y, shift ):
        v = 0 * x
        for cx, cy, r in ( ( 0.35, 0.4, 0.2 ), ( 0.7, 0.65, 0.15 ) ):
            d = numpy.hypot( x - cx - shift, y - cy ) - r
            v = v + numpy.maximum( 1 - ( d / ( 2.5 * h ) ) ** 2, 0 ) ** 2.5
        return v + 3e-3 * v.mean()
    p = ( numpy.arange( N ) + 0.5 ) * h
    q = numpy.arange( N + 1 ) * h
    def solve( shift, weights0 = None ):
        v = rings( q[ :, None ], q[ None, : ], shift )
        img = Image( values = numpy.stack( [ v[ :-1, :-1 ], v[ :-1, 1: ], v[ 1:, :-1 ], v[ 1:, 1: ] ], -1 ), degree = 1 )
        src = SumOfDiracsOnAGrid( ( N, N ), weights = rings( p[ :, None ], p[ None, : ], 0.0 ).reshape( -1 ) )
        return OtProblem( src, img ).solve( Iterative( tol = 1e-3 / N ** 2, max_iter = 100, weights0 = weights0, tuning = Tuning( grid_solver = "dedicated" ) ) )

    cold = solve( 0.7 * h )
    print( { k: cold.stats[ k ] for k in ( "status", "nb_iter", "nb_backtracks", "residual" ) } )
    nu = rings( p[ :, None ], p[ None, : ], 0.0 ).reshape( -1 )
    assert numpy.abs( _host( cold.cell_masses ) - nu / nu.sum() ).max() < 1e-3 / N ** 2
    warm = solve( 0.95 * h, cold.weights )
    print( { k: warm.stats[ k ] for k in ( "status", "nb_iter", "nb_backtracks", "residual" ) } )
    assert warm.converged and int( warm.stats[ "nb_iter" ] ) <= 25 and int( warm.stats[ "nb_backtracks" ] ) <= 40


if test( "the_card_grid_solver_takes_sharp_masses" ):
    import numpy
    from sdot.distributions.Box import Box
    from sdot.distributions.SumOfDiracsOnAGrid import SumOfDiracsOnAGrid
    from sdot.OtProblem import Iterative, OtProblem, Tuning
    _on_card()
    # a thin ring holding nearly all the mass: its cells reach further than the first rings of the exact path, over seeds of almost
    # no mass, and a large part of the cells of the interpolated start goes through ring 2 and the exact path
    N = 128
    u = ( numpy.arange( N ) + 0.5 ) / N
    r = numpy.hypot( u[ :, None ] - 0.5, u[ None, : ] - 0.5 )
    m = numpy.exp( -( ( r - 0.3 ) / 0.02 ) ** 2 ) + 1e-3
    m = ( m / m.sum() ).ravel()
    p = OtProblem( SumOfDiracsOnAGrid( ( N, N ), weights = m ), Box( [ 0.0, 0.0 ], [ 1.0, 1.0 ] ) ).solve( Iterative( tol = 1e-9, tuning = Tuning( grid_solver = "dedicated" ) ) )
    assert p.converged, p.stats
    assert numpy.allclose( _host( p.cell_masses ), m, rtol = 0, atol = 1e-8 )


if test( "the_card_grid_solver_blurs_a_contrasted_image_first" ):
    import numpy
    from matplotlib.path import Path
    from sdot.distributions.Image import Image
    from sdot.distributions.SumOfDiracsOnAGrid import SumOfDiracsOnAGrid
    from sdot.OtProblem import Iterative, OtProblem, Tuning
    _on_card()
    # the white star on black of the CPU's test, as an image of degree 0 and of degree 1: the width continuation of the card
    # ( `gpu/GridNewton2D.cuh::solve`, the CPU's `grid/GridSteps.h::width_continuation`, the values blurred on the host )
    P, N = 256, 32
    t = ( numpy.arange( P + 1 ) + 0.5 ) / P
    x, y = numpy.meshgrid( t, t, indexing = "ij" )
    k = numpy.arange( 10 )
    r, a = numpy.where( k % 2 == 0, 0.42, 0.17 ), numpy.pi / 2 + k * numpy.pi / 5
    star = Path( numpy.stack( [ 0.5 + r * numpy.cos( a ), 0.5 + r * numpy.sin( a ) ], axis = 1 ) )
    v = numpy.maximum( star.contains_points( numpy.stack( [ x.ravel(), y.ravel() ], axis = 1 ) ).reshape( P + 1, P + 1 ).astype( float ), 1e-3 )
    for img in ( Image( v[ :-1, :-1 ].copy() ), Image( values = numpy.stack( [ v[ :-1, :-1 ], v[ :-1, 1: ], v[ 1:, :-1 ], v[ 1:, 1: ] ], -1 ), degree = 1 ) ):
        p = OtProblem( SumOfDiracsOnAGrid( ( N, N ) ), img ).solve( Iterative( tol = 1e-9, max_iter = 100, on_failure = "ignore",
                                                                                tuning = Tuning( grid_solver = "dedicated" ) ) )
        print( { k: p.stats[ k ] for k in ( "status", "nb_iter", "nb_backtracks", "nb_continuation_steps", "residual", "grid_solver" ) } )
        assert p.converged and "card" in p.stats[ "grid_solver" ] and int( p.stats[ "nb_continuation_steps" ] ) > 1, p.stats
        assert numpy.abs( _host( p.cell_masses ) - 1 / N ** 2 ).max() < 1e-9

if test( "every_step_of_the_card_grid_solver_reaches_the_same_plan" ):
    import numpy
    from matplotlib.path import Path
    from sdot.distributions.Image import Image
    from sdot.distributions.SumOfDiracsOnAGrid import SumOfDiracsOnAGrid
    from sdot.OtProblem import Iterative, OtProblem, Tuning
    _on_card()
    # the steps of `grid/GridSteps.h::GridStep` on the card ( `alpha*` by `AlphaGridFn`, the crossings by `tau_limit`, the dual by
    # `DualSlopeFn` ): the CPU's test `every_step_of_the_grid_solver_reaches_the_same_plan`
    P, N = 256, 32
    t = ( numpy.arange( P ) + 0.5 ) / P
    x, y = numpy.meshgrid( t, t, indexing = "ij" )
    k = numpy.arange( 10 )
    r, a = numpy.where( k % 2 == 0, 0.42, 0.17 ), numpy.pi / 2 + k * numpy.pi / 5
    star = Path( numpy.stack( [ 0.5 + r * numpy.cos( a ), 0.5 + r * numpy.sin( a ) ], axis = 1 ) )
    v = numpy.maximum( star.contains_points( numpy.stack( [ x.ravel(), y.ravel() ], axis = 1 ) ).reshape( P, P ).astype( float ), 1e-3 )
    p = { s: OtProblem( SumOfDiracsOnAGrid( ( N, N ) ), Image( v ) ).solve( Iterative( tol = 1e-9, max_iter = 100, on_failure = "ignore",
                                                                                       tuning = Tuning( grid_solver = "dedicated", step = s ) ) )
          for s in ( "trials", "limits", "search", "optimal" ) }
    print( { s: { k: q.stats[ k ] for k in ( "status", "nb_iter", "nb_diag", "nb_backtracks" ) } for s, q in p.items() } )
    for s, q in p.items():
        assert q.converged and "card" in q.stats[ "grid_solver" ], ( s, q.stats )
        assert numpy.allclose( _host( q.weights ) - _host( q.weights )[ 0 ], _host( p[ "trials" ].weights ) - _host( p[ "trials" ].weights )[ 0 ], atol = 1e-6 ), s
    nd = { s: int( q.stats[ "nb_diag" ] ) for s, q in p.items() }
    assert nd[ "search" ] <= nd[ "trials" ] and nd[ "optimal" ] <= nd[ "limits" ], nd
