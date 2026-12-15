from errand import test, skip

if test( "lloyd_on_a_square_reaches_the_regular_grid" ):
    import numpy
    from sdot import ConvexHull, quantization        # the public API: arrays of the caller, views given to the callback
    # 4 diracs of equal mass on the unit square: the centers of the 4 quadrants
    square = ConvexHull( [ [ 0, 0 ], [ 1, 0 ], [ 1, 1 ], [ 0, 1 ] ] )
    grid = numpy.array( [ [ 0.25, 0.25 ], [ 0.75, 0.25 ], [ 0.25, 0.75 ], [ 0.75, 0.75 ] ] )
    x0 = grid + numpy.random.default_rng( 0 ).uniform( -0.1, 0.1, grid.shape )
    costs = []
    x = quantization( square, x0, tol = 1e-6, callback = lambda it, pos, plan: costs.append( float( plan.cost ) ) )
    assert isinstance( x, numpy.ndarray ) and x.shape == ( 4, 2 )
    assert numpy.abs( x - grid ).max() < 1e-4
    # Lloyd is a descent on W_2^2
    assert all( b <= a + 1e-12 for a, b in zip( costs, costs[ 1: ] ) )


if test( "the_callback_receives_the_positions_of_each_solve" ):
    import numpy
    from sdot import ConvexHull, quantization        # the public API: arrays of the caller, views given to the callback
    square = ConvexHull( [ [ 0, 0 ], [ 1, 0 ], [ 1, 1 ], [ 0, 1 ] ] )
    x0 = numpy.random.default_rng( 1 ).uniform( 0, 1, ( 50, 2 ) )
    seen = []
    x = quantization( square, x0, callback = lambda it, pos, plan: seen.append( ( it, numpy.asarray( pos ) ) ) )
    assert [ it for it, _ in seen ] == list( range( len( seen ) ) )
    assert numpy.array_equal( seen[ 0 ][ 1 ], x0 )
    assert len( seen ) > 1 and not numpy.allclose( seen[ -1 ][ 1 ], x0 )


if test( "max_iter_reached_warns" ):
    import numpy
    import pytest
    from sdot import ConvexHull, quantization        # the public API: arrays of the caller, views given to the callback
    square = ConvexHull( [ [ 0, 0 ], [ 1, 0 ], [ 1, 1 ], [ 0, 1 ] ] )
    x0 = numpy.random.default_rng( 2 ).uniform( 0, 1, ( 50, 2 ) )
    with pytest.warns( UserWarning, match = "iterations without reaching" ):
        quantization( square, x0, max_iter = 2 )


if test( "a_number_of_diracs_starts_them_in_the_support" ):
    import numpy
    from loom.tensor.host import to_host          # ( on a card, the positions and the barycenters are tensors of the card )
    from sdot import ConvexHull, quantization        # the public API: arrays of the caller, views given to the callback
    from sdot.quantization import uniform_in_support
    tri = ConvexHull( [ [ 0, 0 ], [ 1, 0 ], [ 0, 1 ] ] )
    x0 = uniform_in_support( tri, 500, seed = 3 )
    assert x0.shape == ( 500, 2 ) and numpy.all( x0 >= 0 ) and numpy.all( x0.sum( axis = 1 ) <= 1 )
    seen = []
    x = quantization( tri, 500, seed = 3, callback = lambda it, pos, plan: seen.append( numpy.asarray( to_host( pos ) ) ) )
    assert numpy.array_equal( seen[ 0 ], x0 ) and x.shape == ( 500, 2 )


if test( "a_mesh_starts_its_diracs_by_mass" ):
    # drawn in the box of the domain, the seeds around a mesh ( zero density ) had no mass, and the first solve did not converge
    import numpy
    from scipy.spatial import Delaunay
    from sdot import Mesh, quantization
    rng = numpy.random.default_rng( 0 )
    nodes = numpy.concatenate( [ [ [ 0, 0 ], [ 1, 0 ], [ 0, 1 ], [ 1, 1 ] ], rng.random( ( 300, 2 ) ) ] )
    sx = Delaunay( nodes ).simplices
    values = numpy.ones( sx.shape )
    values[ numpy.linalg.norm( nodes[ sx ].mean( 1 ) - 0.5, axis = 1 ) < 0.25 ] = 0           # a hole
    mesh = Mesh( nodes, sx, values = values )
    x0 = mesh.random_points( 2000, seed = 1 )
    assert numpy.all( ( x0 >= 0 ) & ( x0 <= 1 ) ) and not numpy.any( numpy.linalg.norm( x0 - 0.5, axis = 1 ) < 0.2 )
    x = quantization( mesh, 500, seed = 0, max_iter = 5 )
    assert x.shape == ( 500, 2 )


if test( "the_settings_of_the_transport_go_through" ):
    # `periodicity`, `target_mass` ( partial transport ) and `radial_func` reach the transports of the iterations
    import numpy
    from loom.tensor.host import to_host
    from sdot import Box, RadialExp, quantization
    host = lambda a: numpy.asarray( to_host( a ) )
    box = Box( nb_dims = 2 )
    # on a torus: a fixed point of Lloyd, the diracs at the barycenters of their cells ( which may lie across the period )
    last = {}
    def keep( it, pos, plan ):
        last.update( pos = host( pos ), plan = plan )
    quantization( box, 40, seed = 0, periodicity = True, tol = 1e-3, callback = keep )
    pos, plan = last[ "pos" ], last[ "plan" ]
    assert numpy.sqrt( ( ( host( plan.barycenters ) - pos ) ** 2 ).sum( axis = 1 ).mean() ) < 1e-2 / numpy.sqrt( 40 )
    assert numpy.allclose( host( plan.cell_masses ), 1 / 40, atol = 1e-6 )
    # partial: the diracs take half of the square
    quantization( box, 30, seed = 1, target_mass = 0.5, callback = keep )
    assert abs( float( host( last[ "plan" ].cell_masses ).sum() ) - 0.5 ) < 1e-4
    # a radial integrand
    assert host( quantization( box, 30, seed = 2, radial_func = RadialExp( 1e-3 ) ) ).shape == ( 30, 2 )


if test( "the_start_of_a_number_of_diracs_is_a_strategy" ):
    import numpy
    from loom.tensor.host import to_host
    from scipy.spatial import cKDTree
    from sdot import ConvexHull, Image, quantization
    tri = ConvexHull( [ [ 0, 0 ], [ 1, 0 ], [ 0, 1 ] ] )
    x, y = numpy.mgrid[ 0:32, 0:32 ] / 32
    for target in ( tri, Image( 0.05 + numpy.exp( -( ( x - 0.3 )**2 + ( y - 0.3 )**2 ) / 0.02 ) ) ):
        seen = []
        keep = lambda it, pos, plan: seen.append( numpy.asarray( to_host( pos ) ) )
        out = quantization( target, 400, start = "lebesgue", seed = 0, max_iter = 1, tol = 1e3, callback = keep )
        assert out.shape == ( 400, 2 ) and seen[ 0 ].shape == ( 400, 2 )
        # no close pairs, contrary to random points
        assert cKDTree( seen[ 0 ] ).query( seen[ 0 ], 2 )[ 0 ][ :, 1 ].min() > 0.3 * cKDTree( seen[ 0 ] ).query( seen[ 0 ], 2 )[ 0 ][ :, 1 ].mean()
    assert numpy.all( seen[ 0 ] >= 0 )

    # a function of one's own
    mine = numpy.random.default_rng( 5 ).uniform( 0, 1, ( 30, 2 ) )
    seen = []
    quantization( target, 30, start = lambda t, n, seed: mine, max_iter = 1, tol = 1e3, callback = lambda it, pos, plan: seen.append( numpy.asarray( to_host( pos ) ) ) )
    assert numpy.array_equal( seen[ 0 ], mine )

    for bad in ( dict( positions = 10, start = "grid" ), dict( positions = mine, start = "lebesgue" ) ):
        try:
            quantization( target, **bad )
        except ValueError:
            pass
        else:
            assert False, bad


if test( "torch_target_and_numpy_positions" ):
    # on a card the barycenters are a tensor of the card while the positions given stay on the host
    import numpy
    from sdot import ConvexHull, quantization
    try:
        import torch
    except ImportError:
        skip( "torch is not installed" )
    square = ConvexHull( torch.tensor( [ [ 0.0, 0 ], [ 1, 0 ], [ 1, 1 ], [ 0, 1 ] ], dtype = torch.float64 ) )
    x0 = numpy.random.default_rng( 4 ).uniform( 0, 1, ( 50, 2 ) )
    x = quantization( square, x0, max_iter = 3, tol = 0.5 )
    assert tuple( x.shape ) == ( 50, 2 )
