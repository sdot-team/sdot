from errand import test


# THE 1D TRANSPORT BY CELL BOUNDS ( `SdotPlan1dCells`, `sdot/ot1d/bounds_1d.h` ): the partial transport ( `target_mass` below the
# target's ) and the gaussians, which the sort of `SdotPlan1d` does not take.
#
# THE REFERENCE of the partial transport against a UNIFORM density is independent of the C++: in the coordinate of the mass, the
# cells are blocks of lengths `m_i / rho` placed in the order of the diracs without overlap, each block of a cluster centred on
# the barycenter of its diracs -- an isotonic regression with spacings, solved by pooling the adjacent violators ( PAV ) in numpy,
# clamped to the box.


def _pav_uniform( x, m, lo, hi ):
    """the cells `[ a_i, b_i ]` of the partial transport of diracs `x` ( sorted ), masses `m`, against the density 1 on [ lo, hi ]"""
    import numpy
    blocks = []                                          # [ first, last, mass, sum m x ]
    for i in range( len( x ) ):
        blocks.append( [ i, i, m[ i ], m[ i ] * x[ i ] ] )
        while True:
            # the interval of each block: centred on its barycenter, clamped to the box
            def interval( b ):
                c = b[ 3 ] / b[ 2 ]
                a = min( max( c - b[ 2 ] / 2, lo ), hi - b[ 2 ] )
                return a, a + b[ 2 ]
            if len( blocks ) >= 2 and interval( blocks[ -2 ] )[ 1 ] > interval( blocks[ -1 ] )[ 0 ] + 1e-15:
                b = blocks.pop()
                blocks[ -1 ] = [ blocks[ -1 ][ 0 ], b[ 1 ], blocks[ -1 ][ 2 ] + b[ 2 ], blocks[ -1 ][ 3 ] + b[ 3 ] ]
            else:
                break
    a, b = numpy.zeros( len( x ) ), numpy.zeros( len( x ) )
    for bl in blocks:
        c = bl[ 3 ] / bl[ 2 ]
        s = min( max( c - bl[ 2 ] / 2, lo ), hi - bl[ 2 ] )
        for i in range( bl[ 0 ], bl[ 1 ] + 1 ):
            a[ i ], b[ i ] = s, s + m[ i ]
            s += m[ i ]
    return a, b


if test( "partial_against_a_box_matches_the_pooled_reference" ):
    import numpy
    from sdot.OtProblem import OtProblem
    from sdot.distributions.Box import Box
    from sdot.distributions.SumOfDiracs import SumOfDiracs
    from sdot.SdotPlan1dCells import SdotPlan1dCells
    from loom.testing import need
    need( "cpu" )
    rng = numpy.random.default_rng( 0 )
    for n, lo, hi, tm in ( ( 100, 0.2, 0.4, 0.5 ), ( 300, 0.0, 1.0, 0.3 ), ( 50, -0.5, 0.3, 0.9 ), ( 7, 0.9, 1.6, 0.2 ) ):
        x = numpy.sort( rng.uniform( lo, hi, n ) )
        p = OtProblem( SumOfDiracs( x[ :, None ], target_mass = tm ), Box() ).solve()
        assert isinstance( p, SdotPlan1dCells ), type( p )
        ra, rb = _pav_uniform( x, numpy.full( n, tm / n ), 0.0, 1.0 )
        bounds = numpy.asarray( p.cell_bounds )
        assert numpy.allclose( bounds[ :, 0 ], ra, atol = 1e-12 ), ( n, numpy.abs( bounds[ :, 0 ] - ra ).max() )
        assert numpy.allclose( bounds[ :, 1 ], rb, atol = 1e-12 )
        ref_cost = numpy.sum( ( ( rb - x ) ** 3 - ( ra - x ) ** 3 ) / 3 )
        assert abs( float( numpy.asarray( p.cost ) ) - ref_cost ) < 1e-13, ( float( numpy.asarray( p.cost ) ), ref_cost )
        assert numpy.allclose( numpy.asarray( p.cell_masses ), tm / n, rtol = 1e-10 )
        assert numpy.allclose( numpy.asarray( p.barycenters ).ravel(), ( ra + rb ) / 2, atol = 1e-12 )
        # the potentials: zero at the ends of the clusters ( the balls ), continuous inside
        w = numpy.asarray( p.weights )
        assert numpy.all( w > 0 )
        assert numpy.all( ( ra - x ) ** 2 <= w + 1e-12 ) and numpy.all( ( rb - x ) ** 2 <= w + 1e-12 )


if test( "partial_takes_the_mass_around_the_diracs" ):
    # the case the sort got wrong ( 2026-12-04 ): half of the box, diracs in [ 0.2, 0.4 ] -- the cells must be around them,
    # not on the left half of the box
    import numpy
    from sdot.OtProblem import OtProblem
    from sdot.distributions.Box import Box
    from sdot.distributions.SumOfDiracs import SumOfDiracs
    x = numpy.sort( numpy.random.default_rng( 0 ).uniform( 0.2, 0.4, 100 ) )[ :, None ]
    p = OtProblem( SumOfDiracs( x, target_mass = 0.5 ), Box() ).solve()
    b = numpy.asarray( p.barycenters ).ravel()
    assert b.min() > 0.04 and b.max() > 0.5, ( b.min(), b.max() )
    full = OtProblem( SumOfDiracs( x ), Box() ).solve()
    assert float( numpy.asarray( p.cost ) ) < 0.25 * float( numpy.asarray( full.cost ) )


if test( "partial_against_an_image_matches_a_linear_program" ):
    # a non uniform density ( pixels of degree 0 and 1 ): the cost against the exact LP of a fine discretization of the target
    import numpy
    try:
        import scipy.optimize as scipy_opt
    except ImportError:
        from errand import skip
        skip( "scipy, for the linear program of the reference" )
    from sdot.OtProblem import OtProblem
    from sdot.distributions.Image import Image
    from sdot.distributions.SumOfDiracs import SumOfDiracs
    rng = numpy.random.default_rng( 1 )
    n, tm = 12, 0.4
    x = numpy.sort( rng.uniform( 0.1, 0.9, n ) )
    for degree in ( 0, 1 ):
        vals = rng.uniform( 0.2, 2.0, ( 5, 2 ) if degree else 5 )
        img = Image( vals, degree = degree ) if degree else Image( vals )
        p = OtProblem( SumOfDiracs( x[ :, None ], target_mass = tm ), img ).solve()
        # the density, discretized in N points ( mass by the midpoint rule of the pieces )
        N = 1500
        y = ( numpy.arange( N ) + 0.5 ) / N
        k = numpy.minimum( ( y * 5 ).astype( int ), 4 )
        t = y * 5 - k
        rho = ( vals[ k, 0 ] * ( 1 - t ) + vals[ k, 1 ] * t ) if degree else vals[ k ]
        mu = rho / N
        mu *= 1 / mu.sum()
        # transport plan P[ i, j ] >= 0, sum_j P = tm / n, sum_i P <= mu
        C = ( x[ :, None ] - y[ None, : ] ) ** 2
        A_eq = numpy.kron( numpy.eye( n ), numpy.ones( N ) )
        A_ub = numpy.kron( numpy.ones( n ), numpy.eye( N ) )
        r = scipy_opt.linprog( C.ravel(), A_ub = A_ub, b_ub = mu, A_eq = A_eq, b_eq = numpy.full( n, tm / n ), bounds = ( 0, None ), method = "highs" )
        assert r.status == 0
        c = float( numpy.asarray( p.cost ) )
        assert abs( c - r.fun ) < 2e-3 * r.fun, ( degree, c, r.fun )
        assert numpy.allclose( numpy.asarray( p.cell_masses ), tm / n, rtol = 1e-9 )


if test( "partial_seeds_outside_the_support" ):
    import numpy
    from sdot.OtProblem import OtProblem
    from sdot.distributions.Box import Box
    from sdot.distributions.SumOfDiracs import SumOfDiracs
    x = numpy.array( [ -0.5, 0.1, 0.11, 1.7, 0.5 ] )
    p = OtProblem( SumOfDiracs( x[ :, None ], target_mass = 0.5 ), Box() ).solve()
    bounds = numpy.asarray( p.cell_bounds )
    assert numpy.allclose( bounds, [ [ 0, 0.1 ], [ 0.1, 0.2 ], [ 0.2, 0.3 ], [ 0.9, 1.0 ], [ 0.45, 0.55 ] ], atol = 1e-12 ), bounds


if test( "gaussians_balanced_and_partial" ):
    # the CDF of a mixture inverted in closed form ( erf ): the cells hold their masses, the barycenters are those of the
    # quadrature of the density
    import math
    import numpy
    from sdot.OtProblem import OtProblem
    from sdot.distributions.SumOfDiracs import SumOfDiracs
    from sdot.distributions.SumOfGaussians import SumOfGaussians
    rng = numpy.random.default_rng( 2 )
    n = 200
    x = rng.uniform( 0, 1, n )
    g = SumOfGaussians( numpy.array( [ [ 0.3 ], [ 0.6 ] ] ), numpy.array( [ 0.1, 0.05 ] ), weights = numpy.array( [ 0.6, 0.4 ] ), support_sigmas = None )
    for tm in ( 1.0, 0.5 ):
        p = OtProblem( SumOfDiracs( x[ :, None ], target_mass = tm ), g ).solve()
        assert numpy.allclose( numpy.asarray( p.cell_masses ), tm / n, rtol = 1e-9 )
        # the cost against a fine quadrature of the cells
        bounds = numpy.asarray( p.cell_bounds )
        def rho( y ):
            return sum( w * numpy.exp( - ( y - c ) ** 2 / ( 2 * s * s ) ) / ( math.sqrt( 2 * math.pi ) * s ) for c, s, w in ( ( 0.3, 0.1, 0.6 ), ( 0.6, 0.05, 0.4 ) ) )
        tg, wg = numpy.polynomial.legendre.leggauss( 400 )
        ref = 0.0
        for i in range( n ):
            a, b = max( bounds[ i, 0 ], -2.0 ), min( bounds[ i, 1 ], 3.0 )
            yy = ( a + b ) / 2 + ( b - a ) / 2 * tg
            ref += ( b - a ) / 2 * numpy.sum( wg * ( yy - x[ i ] ) ** 2 * rho( yy ) )
        assert abs( float( numpy.asarray( p.cost ) ) - ref ) < 1e-10 * ref, ( tm, float( numpy.asarray( p.cost ) ), ref )


if test( "gaussians_against_the_power_diagram_in_2d" ):
    # the same transport, embedded in 2D: the diracs on a line, the target a product of the 1D mixture and a thin uniform band --
    # the cells are then bands, and the costs agree up to the band's own variance ( zero: the diracs are on its middle line )
    import numpy
    from sdot.OtProblem import OtProblem
    from sdot.distributions.SumOfDiracs import SumOfDiracs
    from sdot.distributions.SumOfGaussians import SumOfGaussians
    from sdot.distributions.Image import Image
    rng = numpy.random.default_rng( 4 )
    n = 40
    x = numpy.sort( rng.uniform( 0.05, 0.95, n ) )
    # the 1D target: an image of 400 pixels sampling a gaussian ( the 2D reference integrates the same pixels )
    N = 400
    yc = ( numpy.arange( N ) + 0.5 ) / N
    v = numpy.exp( - ( yc - 0.5 ) ** 2 / ( 2 * 0.15 ** 2 ) )
    p1 = OtProblem( SumOfDiracs( x[ :, None ], target_mass = 0.6 ), Image( v ) ).solve()
    p2 = OtProblem( SumOfDiracs( numpy.stack( [ x, numpy.full( n, 0.5 / N ) ], 1 ), target_mass = 0.6 ), Image( v[ :, None ], frame = [ 1.0, 1.0 / N ] ) ).solve()
    c1, c2 = float( numpy.asarray( p1.cost ) ), float( numpy.asarray( p2.cost ) )
    # ( 2D: the cells are capped by DISCS, cut by the band of height 1 / N: their ends are off by O( 1 / ( N^2 r ) ) )
    assert abs( c1 - c2 ) < 1e-3 * c1, ( c1, c2 )


if test( "the_derivatives_of_the_cost" ):
    import numpy
    from loom.testing import check_grad, need
    from sdot.OtProblem import OtProblem
    from sdot.distributions.Image import Image
    from sdot.distributions.SumOfDiracs import SumOfDiracs
    from sdot.distributions.SumOfGaussians import SumOfGaussians
    need( "cpu" )
    need( "grad" )
    rng = numpy.random.default_rng( 5 )
    n = 15
    x = numpy.sort( rng.uniform( 0.1, 0.9, n ) )[ :, None ]
    nu = rng.uniform( 0.5, 1.5, n ) * 0.5 / n
    vals = rng.uniform( 0.5, 1.5, 6 )
    coeffs = rng.uniform( 0.5, 1.5, ( 6, 2 ) )

    # ( the masses DECLARED: under a trace, `target_mass = None` would leave the masses unknown to the dispatch )
    def cost_img( p, q, v ):
        return OtProblem( SumOfDiracs( p, weights = q, target_mass = 0.5 ), Image( v ) ).solve().cost
    check_grad( cost_img, x, nu, vals, seed = 1, eps = 1e-6, rtol = 1e-5, atol = 1e-9 )

    def cost_img1( p, v ):
        return OtProblem( SumOfDiracs( p, target_mass = 0.5 ), Image( v, degree = 1 ) ).solve().cost
    check_grad( cost_img1, x, coeffs, seed = 2, eps = 1e-6, rtol = 1e-5, atol = 1e-9 )

    c0, s0, w0 = numpy.array( [ [ 0.35 ], [ 0.7 ] ] ), numpy.array( [ 0.1, 0.06 ] ), numpy.array( [ 0.6, 0.4 ] )
    for tm in ( 1.0, 0.5 ):
        def cost_g( p, c, s, w, tm = tm ):
            return OtProblem( SumOfDiracs( p, target_mass = tm ), SumOfGaussians( c, s, weights = w, support_sigmas = None ) ).solve().cost
        check_grad( cost_g, x, c0, s0, w0, seed = 3, eps = 1e-6, rtol = 1e-5, atol = 1e-9 )


if test( "under_jit" ):
    import numpy
    from loom.testing import need
    need( "cpu" )
    need( "jax" )
    import jax
    import jax.numpy as jnp
    import sdot
    x = numpy.sort( numpy.random.default_rng( 6 ).uniform( 0.2, 0.6, 30 ) )[ :, None ]

    def cost( p ):
        return sdot.OtProblem( sdot.SumOfDiracs( p, target_mass = 0.5 ), sdot.Box() ).solve().cost
    g0 = jax.grad( cost )( jnp.asarray( x ) )
    g1 = jax.jit( jax.grad( cost ) )( jnp.asarray( x ) )
    assert numpy.allclose( numpy.asarray( g0 ), numpy.asarray( g1 ), atol = 1e-14 )
    assert float( jax.jit( cost )( jnp.asarray( x ) ) ) == float( cost( jnp.asarray( x ) ) )
