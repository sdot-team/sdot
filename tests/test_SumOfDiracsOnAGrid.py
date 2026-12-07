from errand import test


def _host( x ):
    import numpy
    from loom.tensor.host import to_host
    return numpy.asarray( to_host( getattr( x, "value", x ) ), dtype = float )


def _image():
    """a smooth density on the unit square, not constant"""
    import numpy
    from sdot.distributions.Image import Image
    x = ( numpy.arange( 24 ) + 0.5 ) / 24
    return Image( values = 1 + 0.5 * numpy.sin( 5 * x[ :, None ] ) * numpy.cos( 3 * x[ None, : ] ) )


if test( "the_diracs_are_at_the_centres_of_the_cells" ):
    import numpy
    from sdot.distributions.SumOfDiracsOnAGrid import SumOfDiracsOnAGrid
    # C order, the first axis the slowest; the longest side of the grid is 1 by default, as for an `Image`
    g = SumOfDiracsOnAGrid( ( 2, 4 ) )
    assert g.shape == ( 2, 4 ) and float( _host( g.mass ) ) == 8
    expected = numpy.array( [ [ ( i + 0.5 ) / 4, ( j + 0.5 ) / 4 ] for i in range( 2 ) for j in range( 4 ) ] )
    assert numpy.allclose( _host( g.positions ), expected )

    # `frame` ( the whole grid, lengths or rows ), `cell_frame` ( one cell ), `origin`
    g = SumOfDiracsOnAGrid( ( 2, 2 ), frame = [ 2.0, 1.0 ], origin = numpy.array( [ -1.0, 0.0 ] ) )
    assert numpy.allclose( _host( g.positions ), [ [ -0.5, 0.25 ], [ -0.5, 0.75 ], [ 0.5, 0.25 ], [ 0.5, 0.75 ] ] )
    shear = numpy.array( [ [ 1.0, 0.5 ], [ 0.0, 1.0 ] ] )
    g = SumOfDiracsOnAGrid( ( 3, 2 ), cell_frame = shear )
    k = numpy.array( [ [ i + 0.5, j + 0.5 ] for i in range( 3 ) for j in range( 2 ) ] )
    assert numpy.allclose( _host( g.positions ), k @ shear )
    assert not g.grid.axis_aligned and g.grid.shape == ( 3, 2 )

    # the weights, flat or of the shape of the grid, give the mass
    g = SumOfDiracsOnAGrid( ( 2, 2 ), weights = [ [ 1, 2 ], [ 3, 4 ] ] )
    assert float( _host( g.mass ) ) == 10 and numpy.allclose( _host( g.weights ), [ 1, 2, 3, 4 ] )
    try:
        SumOfDiracsOnAGrid( ( 2, 2 ), weights = [ 1, 2, 3 ] )
        assert False, "3 weights for 4 cells"
    except ValueError:
        pass

if test( "the_normalized_grid_is_still_a_grid" ):
    import numpy
    from sdot.distributions.SumOfDiracsOnAGrid import SumOfDiracsOnAGrid
    from sdot.OtProblem import OtProblem
    g = SumOfDiracsOnAGrid( ( 3, 5 ), frame = [ 0.6, 1.0 ], weights = numpy.arange( 1.0, 16.0 ) )
    n = OtProblem( g, _image() ).source
    assert isinstance( n, SumOfDiracsOnAGrid ) and n.grid.shape == ( 3, 5 )
    assert numpy.isclose( float( _host( n.mass ) ), 1 ) and numpy.allclose( _host( n.weights ), numpy.arange( 1.0, 16.0 ) / 120 )
    assert numpy.allclose( _host( n.positions ), _host( g.positions ) )

if test( "the_grid_diagram_is_the_diagram_of_the_positions" ):
    import numpy
    from loom.testing import need
    from sdot.PowerDiagram import PowerDiagram
    from sdot.distributions.SumOfDiracsOnAGrid import SumOfDiracsOnAGrid
    need( "cpu" )
    # weights with a smooth part and noise, a sheared grid, a grid larger than the image ( empty cells ): same cells, same
    # facets, same moments as the BSP's diagram on the positions
    rng = numpy.random.default_rng( 2 )
    for shape, kw in ( ( ( 7, 5 ), dict( frame = [ 1.0, 0.8 ] ) ), ( ( 13, 16 ), dict() ),
                       ( ( 9, 11 ), dict( cell_frame = numpy.array( [ [ 0.08, 0.02 ], [ 0.0, 0.07 ] ] ) ) ),
                       ( ( 20, 3 ), dict( frame = [ 1.5, 0.3 ], origin = numpy.array( [ -0.2, 0.3 ] ) ) ) ):
        g = SumOfDiracsOnAGrid( shape, **kw )
        pos = _host( g.positions )
        w = 0.002 * numpy.sin( 7 * pos[ :, 0 ] ) * numpy.cos( 5 * pos[ :, 1 ] ) + 0.001 * rng.standard_normal( len( pos ) )
        a = PowerDiagram( None, w, accelerator = g.grid, distribution = _image(), kernel_dtype = "FP64" )
        b = PowerDiagram( pos, w, distribution = _image(), kernel_dtype = "FP64" )
        assert type( a ).__name__ == "PowerDiagram_Grid"
        assert numpy.allclose( _host( a.measures ), _host( b.measures ), atol = 1e-14 ), shape
        assert numpy.allclose( _host( a.positions ), pos )
        ma, mb = a.moments, b.moments
        for x, y in zip( ma, mb ):
            assert numpy.allclose( _host( x ), _host( y ), atol = 1e-13 ), shape
        ra, rb = a.hessian_rows(), b.hessian_rows()
        assert numpy.array_equal( _host( ra[ 0 ] ), _host( rb[ 0 ] ) ), shape

if test( "a_solve_on_the_grid_is_that_on_its_diracs" ):
    import numpy
    from loom.testing import need
    from sdot.distributions.SumOfDiracs import SumOfDiracs
    from sdot.distributions.SumOfDiracsOnAGrid import SumOfDiracsOnAGrid
    from sdot.OtProblem import ot_solve
    need( "cpu" )
    # uniform masses, then masses that vary from one cell to the next ( in C order )
    rng = numpy.random.default_rng( 1 )
    for weights in ( None, rng.uniform( 0.5, 1.5, size = ( 12, 9 ) ) ):
        g = SumOfDiracsOnAGrid( ( 12, 9 ), weights = weights, frame = [ 0.9, 0.7 ], origin = numpy.array( [ 0.05, 0.1 ] ) )
        ref = SumOfDiracs( _host( g.positions ), weights = None if weights is None else weights.reshape( -1 ) )
        p = ot_solve( g, _image(), tol = 1e-10 )
        q = ot_solve( ref, _image(), tol = 1e-10 )
        assert p.converged and q.converged
        assert type( p._pd ).__name__ == "PowerDiagram_Grid" and type( q._pd ).__name__ != "PowerDiagram_Grid"
        assert numpy.allclose( _host( p.weights ), _host( q.weights ), atol = 1e-9 ), numpy.abs( _host( p.weights ) - _host( q.weights ) ).max()
        assert numpy.isclose( float( _host( p.cost ) ), float( _host( q.cost ) ), rtol = 1e-9 )
        m = _host( p.cell_masses ).reshape( -1 )
        nu = numpy.ones( 108 ) if weights is None else weights.reshape( -1 )
        assert numpy.allclose( m, nu / nu.sum(), atol = 1e-9 )

if test( "a_periodic_solve_on_the_grid" ):
    import numpy
    from loom.testing import need
    from sdot.distributions.SumOfDiracs import SumOfDiracs
    from sdot.distributions.SumOfDiracsOnAGrid import SumOfDiracsOnAGrid
    from sdot.OtProblem import Iterative, OtProblem
    need( "cpu" )
    g = SumOfDiracsOnAGrid( ( 8, 8 ), frame = [ 0.5, 0.5 ], origin = numpy.array( [ 0.4, 0.3 ] ) )
    p = OtProblem( g, _image(), periodicity = True ).solve( Iterative( tol = 1e-10 ) )
    q = OtProblem( SumOfDiracs( _host( g.positions ) ), _image(), periodicity = True ).solve( Iterative( tol = 1e-10 ) )
    assert p.converged and numpy.allclose( _host( p.weights ), _host( q.weights ), atol = 1e-9 )
    assert type( p._pd ).__name__ != "PowerDiagram_Grid"         # ( a periodicity: the positions, made for the solve )
    assert "periodicity" in p.stats[ "grid_fallback" ]           # ( ... and said )

if test( "a_3d_solve_on_the_grid" ):
    import numpy
    from loom.testing import need
    from sdot.distributions.Image import Image
    from sdot.distributions.SumOfDiracs import SumOfDiracs
    from sdot.distributions.SumOfDiracsOnAGrid import SumOfDiracsOnAGrid
    from sdot.OtProblem import ot_solve
    need( "cpu" )
    x = ( numpy.arange( 6 ) + 0.5 ) / 6
    img = Image( values = 1 + 0.5 * x[ :, None, None ] * x[ None, :, None ] + 0.3 * x[ None, None, : ] )
    g = SumOfDiracsOnAGrid( ( 4, 5, 3 ), frame = [ 0.9, 1.0, 0.8 ], weights = numpy.linspace( 1, 2, 60 ) )
    p = ot_solve( g, img, tol = 1e-10 )
    q = ot_solve( SumOfDiracs( _host( g.positions ), weights = numpy.linspace( 1, 2, 60 ) ), img, tol = 1e-10 )
    assert p.converged and type( p._pd ).__name__ == "PowerDiagram_Grid"
    assert numpy.allclose( _host( p.weights ), _host( q.weights ), atol = 1e-9 )
    assert numpy.allclose( _host( p.barycenters ), _host( q.barycenters ), atol = 1e-9 )

if test( "a_1d_grid_goes_to_the_1d_plan" ):
    import numpy
    from loom.testing import need
    from sdot.SdotPlan1d import SdotPlan1d
    from sdot.distributions.SumOfDiracs1d import SumOfDiracs1d
    from sdot.distributions.SumOfDiracsOnAGrid import SumOfDiracsOnAGrid
    from sdot.distributions.Image import Image
    need( "cpu" )
    values = numpy.array( [ 1.0, 0.2, 3.0, 1.0, 0.5 ] )
    g = SumOfDiracsOnAGrid( 7, frame = [ 1.0 ], weights = numpy.arange( 1.0, 8.0 ) )
    p = SdotPlan1d( g, Image( values = values ), with_barycenters = True )
    q = SdotPlan1d( SumOfDiracs1d( positions = _host( g.positions )[ :, 0 ], weights = numpy.arange( 1.0, 8.0 ) ),
                    Image( values = values ), with_barycenters = True )
    assert numpy.isclose( float( _host( p.cost ) ), float( _host( q.cost ) ) )
    assert numpy.allclose( _host( p.barycenters ).reshape( -1 ), _host( q.barycenters ).reshape( -1 ) )

def _grid_masses( N ):
    import numpy
    u = ( numpy.arange( N ) + 0.5 ) / N
    X, Y = numpy.meshgrid( u, u, indexing = "ij" )
    m = numpy.exp( -( ( X - 0.35 ) ** 2 + ( Y - 0.6 ) ** 2 ) / 0.08 ) + 0.3
    return m.ravel() / m.sum()


if test( "the_dedicated_solver_is_the_solver_of_the_cells" ):
    import numpy
    from loom.testing import need
    from sdot.distributions.Box import Box
    from sdot.distributions.SumOfGaussians import SumOfGaussians
    from sdot.distributions.SumOfDiracsOnAGrid import SumOfDiracsOnAGrid
    from sdot.OtProblem import Iterative, OtProblem, Tuning
    need( "cpu" )
    from sdot.distributions.Image import Image
    # the uniform density, images of constant pixels ( square, then 40 x 24 on the square ), a sum of gaussians ( the densities
    # of `GridDensities.h` ) and a polynomial image ( sdot's cells ), straight on 64 x 64 then coarse to fine from 32: the same
    # plan as the generic solver on the grid's diagram ( `grid_solver = "cells"` )
    x, y = ( numpy.arange( 40 ) + 0.5 ) / 40, ( numpy.arange( 24 ) + 0.5 ) / 24
    coeffs = 0.5 + numpy.random.default_rng( 0 ).random( ( 6, 6, 4 ) )
    targets = ( ( "uniform density", lambda: Box( [ 0.0, 0.0 ], [ 1.0, 1.0 ] ) ), ( "image", _image ),
                ( "image", lambda: Image( values = 1 + 0.6 * numpy.cos( 4 * x[ :, None ] + 2 * y[ None, : ] ), frame = [ 1.0, 1.0 ] ) ),
                ( "gaussians", lambda: SumOfGaussians( numpy.array( [ [ 0.3, 0.4 ], [ 0.7, 0.6 ] ] ), numpy.array( [ 0.2, 0.25 ] ),
                                                       weights = numpy.array( [ 1.0, 0.7 ] ), support_box = ( [ 0.0, 0.0 ], [ 1.0, 1.0 ] ) ) ),
                ( "gaussians", lambda: SumOfGaussians( numpy.array( [ [ 0.5, 0.5 ] ] ), numpy.array( [ 0.08 ] ), support_box = ( [ 0.0, 0.0 ], [ 1.0, 1.0 ] ) ) ),
                ( "sdot cells", lambda: Image( values = coeffs, degree = 1 ) ) )
    m = _grid_masses( 64 )
    for kind, target in targets:
        ref = OtProblem( SumOfDiracsOnAGrid( ( 64, 64 ), weights = m ), target() ).solve( Iterative( tol = 1e-12, tuning = Tuning( grid_solver = "cells" ) ) )
        for n0 in ( 64, 32 ):
            p = OtProblem( SumOfDiracsOnAGrid( ( 64, 64 ), weights = m ), target() ).solve(
                Iterative( tol = 1e-12, tuning = Tuning( grid_solver = "dedicated", grid_n0 = n0 ) ) )
            assert p.converged and p.stats[ "grid_solver" ] == f"dedicated ( { kind } )", p.stats
            # ( the gaussians: the steps of the width continuation first, on the coarsest level )
            steps = ( 1 if n0 == 64 else 2 )
            assert p.stats[ "nb_continuation_steps" ] == steps or ( kind == "gaussians" and p.stats[ "nb_continuation_steps" ] > steps ), p.stats
            assert numpy.allclose( _host( p.weights ), _host( ref.weights ), atol = 1e-9 ), ( kind, numpy.abs( _host( p.weights ) - _host( ref.weights ) ).max() )
            assert numpy.allclose( _host( p.cell_masses ), _host( ref.cell_masses ), atol = 1e-11 )
            assert numpy.allclose( _host( p.barycenters ), _host( ref.barycenters ), atol = 1e-8 )
            assert numpy.isclose( float( _host( p.cost ) ), float( _host( ref.cost ) ), rtol = 1e-8 )

if test( "the_dedicated_solver_takes_any_N" ):
    import numpy
    from loom.testing import need
    from sdot.distributions.Box import Box
    from sdot.distributions.SumOfGaussians import SumOfGaussians
    from sdot.distributions.SumOfDiracsOnAGrid import SumOfDiracsOnAGrid
    from sdot.OtProblem import Iterative, OtProblem, Tuning
    need( "cpu" )
    # N not a power of two: SIMD blocks with a tail ( N % 32 ), coarse levels of odd sizes ( 75 -> 38 -> 19, cells of side 2^l h
    # from the corner, the last ones past the box ), the mipmap of the exact cells past the grid; against the generic solver on the grid's diagram
    targets = ( ( "image", _image ),
                ( "gaussians", lambda: SumOfGaussians( numpy.array( [ [ 0.3, 0.4 ], [ 0.7, 0.6 ] ] ), numpy.array( [ 0.2, 0.25 ] ),
                                                       weights = numpy.array( [ 1.0, 0.7 ] ), support_box = ( [ 0.0, 0.0 ], [ 1.0, 1.0 ] ) ) ) )
    for N in ( 40, 75 ):
        m = _grid_masses( N )
        for kind, target in targets:
            ref = OtProblem( SumOfDiracsOnAGrid( ( N, N ), weights = m ), target() ).solve( Iterative( tol = 1e-12, tuning = Tuning( grid_solver = "cells" ) ) )
            for n0 in ( N, 32 ):
                p = OtProblem( SumOfDiracsOnAGrid( ( N, N ), weights = m ), target() ).solve(
                    Iterative( tol = 1e-12, tuning = Tuning( grid_solver = "dedicated", grid_n0 = n0 ) ) )
                assert p.converged and p.stats[ "grid_solver" ] == f"dedicated ( { kind } )", p.stats
                assert numpy.allclose( _host( p.weights ), _host( ref.weights ), atol = 1e-9 ), ( N, kind, numpy.abs( _host( p.weights ) - _host( ref.weights ) ).max() )
                assert numpy.allclose( _host( p.cell_masses ), _host( ref.cell_masses ), atol = 1e-11 )
                assert numpy.allclose( _host( p.barycenters ), _host( ref.barycenters ), atol = 1e-8 )

if test( "the_dedicated_solver_takes_rectangles" ):
    import numpy
    from loom.testing import need
    from sdot.distributions.Image import Image
    from sdot.distributions.SumOfGaussians import SumOfGaussians
    from sdot.distributions.SumOfDiracsOnAGrid import SumOfDiracsOnAGrid
    from sdot.OtProblem import Iterative, OtProblem, Tuning
    need( "cpu" )
    # Na x Nb, any sizes ( sides under 32, a row ): coarse levels of ceil( n / 2^l ) cells over the same box ( odd counts: cells
    # past the box, seeds outside it ); against the generic solver on the grid's diagram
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
            p = OtProblem( SumOfDiracsOnAGrid( shape, weights = m ), target() ).solve( Iterative( tol = 1e-12, tuning = Tuning( grid_solver = "dedicated", grid_n0 = 32 ) ) )
            assert p.converged and p.stats[ "grid_solver" ] == f"dedicated ( { kind } )", ( shape, p.stats )
            assert numpy.allclose( _host( p.weights ), _host( ref.weights ), atol = 1e-9 ), ( shape, kind, numpy.abs( _host( p.weights ) - _host( ref.weights ) ).max() )
            assert numpy.allclose( _host( p.cell_masses ), _host( ref.cell_masses ), atol = 1e-11 )
            assert numpy.allclose( _host( p.barycenters ), _host( ref.barycenters ), atol = 1e-8 )

if test( "the_dedicated_solver_in_3d" ):
    import numpy
    from loom.testing import need
    from sdot.distributions.Box import Box
    from sdot.distributions.SumOfDiracsOnAGrid import SumOfDiracsOnAGrid
    from sdot.OtProblem import Iterative, OtProblem, Tuning
    need( "cpu" )
    # the skeleton of `grid/GridNewton3D.h`: the uniform density on the box, the cells by their octant pieces ( `Octant3.h` ), coarse
    # levels of ceil( n / 2^l ) cells; against the generic path ( `PowerDiagram_Grid` )
    for shape in ( ( 12, 12, 12 ), ( 16, 9, 13 ), ( 5, 7, 3 ), ( 1, 4, 6 ) ):
        L = numpy.array( shape, dtype = float ) / max( shape )
        X, Y, Z = numpy.meshgrid( *[ ( numpy.arange( m ) + 0.5 ) / m for m in shape ], indexing = "ij" )
        m = ( numpy.exp( -( ( X - 0.35 ) ** 2 + ( Y - 0.6 ) ** 2 + ( Z - 0.5 ) ** 2 ) / 0.08 ) + 0.3 ).ravel()
        m /= m.sum()
        ref = OtProblem( SumOfDiracsOnAGrid( shape, weights = m ), Box( [ 0.0 ] * 3, L ) ).solve( Iterative( tol = 1e-12, tuning = Tuning( grid_solver = "cells" ) ) )
        p = OtProblem( SumOfDiracsOnAGrid( shape, weights = m ), Box( [ 0.0 ] * 3, L ) ).solve( Iterative( tol = 1e-12, tuning = Tuning( grid_solver = "dedicated", grid_n0 = 8 ) ) )
        assert p.converged and p.stats[ "grid_solver" ] == "dedicated 3D ( uniform density )", ( shape, p.stats )
        w, wr = _host( p.weights ), _host( ref.weights )
        assert numpy.allclose( w - w[ 0 ], wr - wr[ 0 ], atol = 1e-9 ), ( shape, numpy.abs( ( w - w[ 0 ] ) - ( wr - wr[ 0 ] ) ).max() )
        assert numpy.allclose( _host( p.cell_masses ), _host( ref.cell_masses ), atol = 1e-11 ), shape
        assert numpy.allclose( _host( p.barycenters ), _host( ref.barycenters ), atol = 1e-8 ), shape
        assert numpy.isclose( float( _host( p.cost ) ), float( _host( ref.cost ) ), rtol = 1e-8 ), shape

if test( "the_dedicated_solver_starts_from_given_weights" ):
    import numpy
    from loom.testing import need
    from sdot.distributions.SumOfDiracsOnAGrid import SumOfDiracsOnAGrid
    from sdot.OtProblem import Iterative, OtProblem, Tuning
    need( "cpu" )
    m = _grid_masses( 32 )
    pb = OtProblem( SumOfDiracsOnAGrid( ( 32, 32 ), weights = m ), _image() )
    p = pb.solve( Iterative( tol = 1e-12 ) )
    q = OtProblem( SumOfDiracsOnAGrid( ( 32, 32 ), weights = m ), _image() ).solve( Iterative( tol = 1e-12, weights0 = _host( p.weights ) ) )
    assert q.converged and q.stats[ "nb_iter" ] <= 1 and q.stats[ "nb_continuation_steps" ] == 1
    assert numpy.allclose( _host( q.weights ), _host( p.weights ), atol = 1e-10 )

if test( "what_the_dedicated_solver_does_not_take_goes_to_the_cells" ):
    import numpy
    from loom.testing import need
    from sdot.distributions.Box import Box
    from sdot.distributions.SumOfDiracsOnAGrid import SumOfDiracsOnAGrid
    from sdot.OtProblem import Iterative, OtProblem, Tuning
    need( "cpu" )
    # rectangular cells, a target that is not on the box of the grid
    for g, target in ( ( SumOfDiracsOnAGrid( ( 32, 32 ), frame = [ 1.0, 0.5 ] ), Box( [ 0.0, 0.0 ], [ 1.0, 0.5 ] ) ),
                       ( SumOfDiracsOnAGrid( ( 32, 32 ), frame = [ 0.5, 0.5 ] ), Box( [ 0.0, 0.0 ], [ 1.0, 1.0 ] ) ) ):
        p = OtProblem( g, target ).solve( Iterative( tol = 1e-10 ) )
        assert p.converged and "grid_solver" not in p.stats and type( p._pd ).__name__ == "PowerDiagram_Grid"
        assert "dedicated grid solver declined" in p.stats[ "grid_fallback" ], p.stats.get( "grid_fallback" )   # ( said )
        try:
            OtProblem( g, target ).solve( Iterative( tol = 1e-10, tuning = Tuning( grid_solver = "dedicated" ) ) )
            assert False, "grid_solver = 'dedicated' where it does not apply"
        except ValueError:
            pass

if test( "the_potential_integrals_of_a_p1_image_are_the_derivative_of_the_cost" ):
    import numpy
    from loom.testing import need
    from sdot.distributions.Image import Image
    from sdot.distributions.SumOfDiracsOnAGrid import SumOfDiracsOnAGrid
    from sdot.OtProblem import Iterative, OtProblem
    from sdot.PowerDiagram import PowerDiagram
    need( "cpu" )
    # the diracs of a grid against a P1 image ( nodal values at the corners of its pixels ); the derivative of the cost with
    # respect to the nodal values, by the envelope theorem: the potential against each basis function, through the
    # normalization of the image
    N = 32
    x = numpy.arange( N + 1 ) / N
    X, Y = numpy.meshgrid( x, x, indexing = "ij" )
    nodes = 1 + 0.5 * numpy.cos( 5 * X + 2 * Y ) ** 2 + 0.3 * numpy.exp( -30 * ( ( X - 0.4 ) ** 2 + ( Y - 0.6 ) ** 2 ) )
    c = ( numpy.arange( N ) + 0.5 ) / N
    masses = 1 + 0.4 * numpy.sin( 3 * c[ :, None ] + 1 ) * numpy.cos( 4 * c[ None, : ] )
    corners = ( numpy.s_[ :-1, :-1 ], numpy.s_[ :-1, 1: ], numpy.s_[ 1:, :-1 ], numpy.s_[ 1:, 1: ] )
    coeffs = lambda v: numpy.stack( [ v[ s ] for s in corners ], -1 )

    def solve( v ):
        return OtProblem( SumOfDiracsOnAGrid( ( N, N ), weights = masses ), Image( values = coeffs( v ), degree = 1 ) ).solve( Iterative( tol = 1e-12, max_iter = 200 ) )

    p = solve( nodes )
    pd = PowerDiagram( _host( SumOfDiracsOnAGrid( ( N, N ) ).positions ), _host( p.weights ), distribution = Image( values = coeffs( nodes ), degree = 1 ),
                       kernel_dtype = "FP64" )
    I = _host( pd.potential_integrals() )
    assert I.shape == ( N, N, 4 )
    In, q = numpy.zeros( ( N + 1, N + 1 ) ), numpy.zeros( ( N + 1, N + 1 ) )
    for k, s in enumerate( corners ):
        In[ s ] += I[ ..., k ]
        q[ s ] += 0.25 / N ** 2
    S = float( ( nodes * q ).sum() )
    g = In / S - q * float( ( nodes * In ).sum() ) / S ** 2
    d, eps = numpy.random.default_rng( 0 ).normal( size = nodes.shape ), 1e-5
    fd = ( float( _host( solve( nodes + eps * d ).cost ) ) - float( _host( solve( nodes - eps * d ).cost ) ) ) / ( 2 * eps )
    an = float( ( g * d ).sum() )
    assert abs( fd - an ) < 1e-6 * abs( an ), ( fd, an )

if test( "the_grid_solver_takes_sharp_targets" ):
    import numpy
    from loom.testing import need
    from sdot.OtProblem import OtProblem, Iterative, Tuning
    from sdot.distributions.Image import Image
    from sdot.distributions.SumOfDiracsOnAGrid import SumOfDiracsOnAGrid
    need( "cpu" )
    # thin rings on a dark background, the diracs and the image a fraction of a pixel apart ( a radiograph of hollow spheres and
    # its model ): cells of a hundredth of a pixel beside cells of ten pixels, a Newton step of 100 at the rim of the rings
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
    assert float( _host( cold.cost ) ) > 0

    # the same target a quarter of a pixel further: a few steps from the weights of the first solve
    warm = solve( 0.95 * h, cold.weights )
    print( { k: warm.stats[ k ] for k in ( "status", "nb_iter", "nb_backtracks", "residual" ) } )
    assert int( warm.stats[ "nb_iter" ] ) <= 25 and int( warm.stats[ "nb_backtracks" ] ) <= 40

if test( "the_grid_solver_takes_sharp_masses" ):
    import numpy
    from loom.testing import need
    from sdot.distributions.SumOfGaussians import SumOfGaussians
    from sdot.distributions.SumOfDiracsOnAGrid import SumOfDiracsOnAGrid
    from sdot.OtProblem import Iterative, OtProblem, Tuning
    need( "cpu" )
    # a thin ring holding nearly all the mass: its cells reach further than the first rings of the exact path, over seeds of almost
    # no mass, and the start interpolated from the coarse level has cells that no certificate catches ( the target must not follow them )
    N = 128
    u = ( numpy.arange( N ) + 0.5 ) / N
    r = numpy.hypot( u[ :, None ] - 0.5, u[ None, : ] - 0.5 )
    m = numpy.exp( -( ( r - 0.3 ) / 0.02 ) ** 2 ) + 1e-3
    m = ( m / m.sum() ).ravel()
    target = lambda: SumOfGaussians( numpy.array( [ [ 0.5, 0.5 ] ] ), numpy.array( [ 0.2 ] ), support_box = ( [ 0.0, 0.0 ], [ 1.0, 1.0 ] ) )
    p = OtProblem( SumOfDiracsOnAGrid( ( N, N ), weights = m ), target() ).solve( Iterative( tol = 1e-9, tuning = Tuning( grid_solver = "dedicated" ) ) )
    ref = OtProblem( SumOfDiracsOnAGrid( ( N, N ), weights = m ), target() ).solve( Iterative( tol = 1e-9, tuning = Tuning( grid_solver = "cells" ) ) )
    assert p.converged, p.stats
    assert numpy.allclose( _host( p.cell_masses ), _host( ref.cell_masses ), atol = 1e-8 )

if test( "a_trial_out_of_the_rings_does_not_condemn_the_next_ones" ):
    import numpy
    from loom.testing import need
    from sdot.distributions.Image import Image
    from sdot.distributions.SumOfDiracsOnAGrid import SumOfDiracsOnAGrid
    from sdot.OtProblem import Iterative, OtProblem, Tuning
    need( "cpu" )
    # sharp bands at 30 degrees, a floor of 1e-3: the full first Newton step sends cells past the rings of the exact path. The
    # damped trials after it are judged on their own ( the fused zones once kept `exhausted` from the first one: every trial
    # rejected, status "failure" after 0 iterations )
    P, N = 256, 32
    t = ( numpy.arange( P ) + 0.5 ) / P
    x, y = numpy.meshgrid( t, t, indexing = "ij" )
    th = numpy.deg2rad( 30 )
    v = numpy.maximum( ( numpy.sin( 2 * numpy.pi * ( x * numpy.cos( th ) + y * numpy.sin( th ) ) / 0.25 ) > 0 ).astype( float ), 1e-3 )
    p = OtProblem( SumOfDiracsOnAGrid( ( N, N ) ), Image( v ) ).solve( Iterative( tol = 1e-9, max_iter = 100, on_failure = "ignore",
                                                                                   tuning = Tuning( grid_solver = "dedicated" ) ) )
    print( { k: p.stats[ k ] for k in ( "status", "nb_iter", "nb_backtracks", "residual" ) } )
    assert p.converged and int( p.stats[ "nb_iter" ] ) > 0, p.stats
    assert numpy.abs( _host( p.cell_masses ) - 1 / N ** 2 ).max() < 1e-9

if test( "the_grid_solver_blurs_a_contrasted_image_first" ):
    import numpy
    from matplotlib.path import Path
    from loom.testing import need
    from sdot.distributions.Image import Image
    from sdot.distributions.SumOfDiracsOnAGrid import SumOfDiracsOnAGrid
    from sdot.OtProblem import Iterative, OtProblem, Tuning
    need( "cpu" )
    # a white star on black, a floor of 1e-3: the Voronoi start leaves the dark cells at 1e-3 of their targets, and the jumps
    # crush cells at every full step ( steps of 1e-3, max_iter without the continuation ). The width continuation of the image
    # ( `GridNewton2D.h::solve` ) brings it back to the general path's count
    P, N = 256, 32
    t = ( numpy.arange( P ) + 0.5 ) / P
    x, y = numpy.meshgrid( t, t, indexing = "ij" )
    k = numpy.arange( 10 )
    r, a = numpy.where( k % 2 == 0, 0.42, 0.17 ), numpy.pi / 2 + k * numpy.pi / 5
    star = Path( numpy.stack( [ 0.5 + r * numpy.cos( a ), 0.5 + r * numpy.sin( a ) ], axis = 1 ) )
    v = numpy.maximum( star.contains_points( numpy.stack( [ x.ravel(), y.ravel() ], axis = 1 ) ).reshape( P, P ).astype( float ), 1e-3 )
    p = OtProblem( SumOfDiracsOnAGrid( ( N, N ) ), Image( v ) ).solve( Iterative( tol = 1e-9, max_iter = 100, on_failure = "ignore",
                                                                                   tuning = Tuning( grid_solver = "dedicated" ) ) )
    print( { k: p.stats[ k ] for k in ( "status", "nb_iter", "nb_backtracks", "nb_continuation_steps", "residual" ) } )
    assert p.converged and int( p.stats[ "nb_continuation_steps" ] ) > 1, p.stats
    assert int( p.stats[ "nb_iter" ] ) <= 60, p.stats
    assert numpy.abs( _host( p.cell_masses ) - 1 / N ** 2 ).max() < 1e-9

def _star( P, floor = 1e-3 ):
    import numpy
    from matplotlib.path import Path
    t = ( numpy.arange( P ) + 0.5 ) / P
    x, y = numpy.meshgrid( t, t, indexing = "ij" )
    k = numpy.arange( 10 )
    r, a = numpy.where( k % 2 == 0, 0.42, 0.17 ), numpy.pi / 2 + k * numpy.pi / 5
    star = Path( numpy.stack( [ 0.5 + r * numpy.cos( a ), 0.5 + r * numpy.sin( a ) ], axis = 1 ) )
    return numpy.maximum( star.contains_points( numpy.stack( [ x.ravel(), y.ravel() ], axis = 1 ) ).reshape( P, P ).astype( float ), floor )

if test( "a_bad_warm_start_goes_through_the_width_continuation" ):
    import numpy
    from loom.testing import need
    from sdot.distributions.Image import Image
    from sdot.distributions.SumOfDiracsOnAGrid import SumOfDiracsOnAGrid
    from sdot.OtProblem import Iterative, OtProblem, Tuning
    need( "cpu" )
    # the weights of another image ( the star turned by a quarter ) as the start of the star: most cells under 1e-2 of their targets,
    # more than the repair takes. The width continuation starts from them ( `GridSteps.h`, `Robust::R_WARM` )
    N = 64
    it = lambda w0: Iterative( tol = 1e-9, max_iter = 100, on_failure = "ignore", weights0 = w0, tuning = Tuning( grid_solver = "dedicated" ) )
    other = OtProblem( SumOfDiracsOnAGrid( ( N, N ) ), Image( _star( 256 ).T[ ::-1 ].copy() ) ).solve( it( None ) )
    p = OtProblem( SumOfDiracsOnAGrid( ( N, N ) ), Image( _star( 256 ) ) ).solve( it( other.weights ) )
    print( { k: p.stats[ k ] for k in ( "status", "nb_iter", "nb_diag", "nb_continuation_steps", "residual" ) } )
    assert p.converged and int( p.stats[ "nb_continuation_steps" ] ) > 1, p.stats
    assert numpy.abs( _host( p.cell_masses ) - 1 / N ** 2 ).max() < 1e-9

if test( "a_contrasted_p1_image_converges" ):
    import numpy
    from loom.testing import need
    from sdot.distributions.Image import Image
    from sdot.distributions.SumOfDiracsOnAGrid import SumOfDiracsOnAGrid
    from sdot.OtProblem import Iterative, OtProblem, Tuning
    need( "cpu" )
    # the star as an image of degree 1 ( sdot's cells, `DistCells`, no width continuation of their own ): what the dedicated solver
    # does not converge goes to the generic solver ( `SdotPlanNd._after_grid`, `stats[ "grid_fallback" ]` ) -- never left unconverged
    N = 64
    v = _star( 129 )
    img = Image( values = numpy.stack( [ v[ :-1, :-1 ], v[ :-1, 1: ], v[ 1:, :-1 ], v[ 1:, 1: ] ], -1 ), degree = 1 )
    p = OtProblem( SumOfDiracsOnAGrid( ( N, N ) ), img ).solve( Iterative( tol = 1e-9, max_iter = 100, on_failure = "ignore",
                                                                            tuning = Tuning( grid_solver = "dedicated" ) ) )
    print( { k: p.stats[ k ] for k in ( "status", "nb_iter", "nb_diag", "nb_continuation_steps", "residual" ) }, p.stats.get( "grid_fallback" ) )
    assert p.converged, p.stats
    assert numpy.abs( _host( p.cell_masses ) - 1 / N ** 2 ).max() < 1e-9

if test( "every_step_of_the_grid_solver_reaches_the_same_plan" ):
    import numpy
    from loom.testing import need
    from sdot.distributions.Image import Image
    from sdot.distributions.SumOfDiracsOnAGrid import SumOfDiracsOnAGrid
    from sdot.OtProblem import Iterative, OtProblem, Tuning
    need( "cpu" )
    # the steps of `grid/GridSteps.h::GridStep` ( the rule of `sdotplan/Newton.h` ): the halving ( trials ), the exact crossing of the
    # cells a trial empties ( limits ), plus the dual's secant ( search ), plus `alpha*` when stuck ( optimal, the default ). The star
    # crushes cells at full steps: the same plan for all; the search takes no more diagrams than the halving, `alpha*` fewer than limits
    v = _star( 256 )
    p = { s: OtProblem( SumOfDiracsOnAGrid( ( 32, 32 ) ), Image( v ) ).solve( Iterative( tol = 1e-9, max_iter = 100, on_failure = "ignore",
                                                                                       tuning = Tuning( grid_solver = "dedicated", step = s ) ) )
          for s in ( "trials", "limits", "search", "optimal" ) }
    print( { s: { k: q.stats[ k ] for k in ( "status", "nb_iter", "nb_diag", "nb_backtracks" ) } for s, q in p.items() } )
    for s, q in p.items():
        assert q.converged, ( s, q.stats )
        assert numpy.allclose( _host( q.weights ) - _host( q.weights )[ 0 ], _host( p[ "trials" ].weights ) - _host( p[ "trials" ].weights )[ 0 ], atol = 1e-6 ), s
    nd = { s: int( q.stats[ "nb_diag" ] ) for s, q in p.items() }
    assert nd[ "search" ] <= nd[ "trials" ] and nd[ "optimal" ] < nd[ "limits" ], nd   # ( measured 2026-12-01: 89, 71, 70, 65 )
