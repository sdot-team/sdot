from errand import test


# THE CPU SOLVER IN 4D ( `sdotplan/Solve.h` on `Cell_N` ): it did not compile until 2026-12-04 -- the continuation's ramp of an
# image ( a `Box` is an image of one pixel ) asked its pixels for the mass of a facet, written in 2D and 3D only. In any dimension
# the facets are now integrated on the ( d - 1 )-simplices of their fans ( `LocalN::for_each_facet_simplex`,
# `sdotplan::density_facet_mass` ).


if test( "a_4d_box" ):
    import numpy
    from loom.testing import need
    from sdot.OtProblem import Iterative, OtProblem
    from sdot.distributions.Box import Box
    from sdot.distributions.SumOfDiracs import SumOfDiracs
    need( "cpu" )
    n = 200
    pos = numpy.random.default_rng( 0 ).uniform( 0, 1, ( n, 4 ) )
    p = OtProblem( SumOfDiracs( pos ), Box() ).solve( Iterative( tol = 1e-9 ) )
    m = numpy.asarray( p.cell_masses )
    assert p.converged and numpy.abs( m * n - 1 ).max() < 1e-6, ( p.stats[ "status" ], numpy.abs( m * n - 1 ).max() )
    # the barycenters in the box, the cost that of a plan: sum m_i |x_i - b_i|^2 is below it ( Jensen )
    b = numpy.asarray( p.barycenters )
    assert numpy.all( ( b > 0 ) & ( b < 1 ) )
    assert float( numpy.asarray( p.cost ) ) >= numpy.sum( m * ( ( pos - b ) ** 2 ).sum( 1 ) ) - 1e-12


# GAUSSIANS IN 4D ( `SlicedGaussians4.h`, `integration/StdGaussian4.h` ): a simplex by slices `y_0 = t`, each slice ( a tetrahedron
# or a prism ) integrated exactly by its faces ( `std_tet3` ), Gauss-Legendre across; a facet by the 3D standard measure of its
# tetrahedra in its hyperplane. Until 2026-12-05 the adaptive quadrature of degree 2 ( `PointwiseDensity`, 8 bisections ) left the
# masses 1e-3 off and the solve stagnated at 1e-2.

def _gaussians_4d():
    import numpy
    from sdot.distributions.SumOfGaussians import SumOfGaussians
    c = numpy.random.default_rng( 0 ).uniform( 0.3, 0.7, ( 3, 4 ) )
    return c, SumOfGaussians( c, numpy.full( 3, 0.15 ) )


if test( "the_4d_cells_of_gaussians_sum_to_their_mass_in_the_box" ):
    # the cells partition the domain, the box of the supports ( 6 standard deviations around each gaussian ): their masses add up
    # to the mass of the gaussians there ( a product of `erf`s ), whatever the seeds
    import numpy
    from scipy.special import erf
    from loom.testing import need
    from sdot.PowerDiagram import PowerDiagram
    need( "cpu" )
    c, g = _gaussians_4d()
    lo, hi = c.min( 0 ) - 6 * 0.15, c.max( 0 ) + 6 * 0.15
    Phi = lambda x: 0.5 * ( 1 + erf( x / numpy.sqrt( 2 ) ) )
    exact = numpy.mean( [ numpy.prod( Phi( ( hi - cc ) / 0.15 ) - Phi( ( lo - cc ) / 0.15 ) ) for cc in c ] )
    for n, seed in ( ( 1, 0 ), ( 7, 1 ), ( 20, 2 ) ):
        pos = numpy.random.default_rng( seed ).uniform( 0.1, 0.9, ( n, 4 ) )
        m = numpy.asarray( PowerDiagram( pos, numpy.zeros( n ), distribution = g, kernel_dtype = "FP64" ).measures ).reshape( -1 )
        assert abs( m.sum() - exact ) < 3e-8, ( n, m.sum() - exact )          # ( 1e-11 for one cell, 8e-9 for 20; 1e-3 before the slices )


if test( "the_4d_hessian_of_gaussians_is_its_finite_difference" ):
    import numpy
    from loom.testing import need
    from sdot.PowerDiagram import PowerDiagram
    need( "cpu" )
    c, g = _gaussians_4d()
    n = 6
    pos = numpy.random.default_rng( 3 ).uniform( 0.2, 0.8, ( n, 4 ) )
    w = numpy.zeros( n )
    mk = lambda w: PowerDiagram( pos, w, distribution = g, kernel_dtype = "FP64" )
    cnt, ids, vals = mk( w ).hessian_rows()
    J = numpy.zeros( ( n, n ) )
    for i in range( n ):
        for r in range( cnt[ i ] ):
            j = ids[ i, r ]
            if j >= 0 and j != i:
                J[ i, j ] -= vals[ i, r ]
                J[ i, i ] += vals[ i, r ]
    h = 1e-5
    for j in range( n ):
        wp, wm = w.copy(), w.copy()
        wp[ j ] += h
        wm[ j ] -= h
        fd = ( numpy.asarray( mk( wp ).measures ) - numpy.asarray( mk( wm ).measures ) ).reshape( -1 ) / ( 2 * h )
        assert numpy.abs( J[ :, j ] - fd ).max() < 1e-5 * numpy.abs( J ).max(), ( j, numpy.abs( J[ :, j ] - fd ).max() )


if test( "a_4d_transport_towards_gaussians_converges" ):
    import numpy
    from loom.testing import need
    from sdot.OtProblem import Iterative, OtProblem
    from sdot.distributions.SumOfDiracs import SumOfDiracs
    need( "cpu" )
    c, g = _gaussians_4d()
    n = 30
    pos = numpy.clip( numpy.random.default_rng( 4 ).normal( 0.5, 0.15, ( n, 4 ) ), 0.01, 0.99 )
    p = OtProblem( SumOfDiracs( pos ), g ).solve( Iterative( tol = 1e-9 ) )
    m = numpy.asarray( p.cell_masses )
    assert p.converged and numpy.abs( m * n - 1 ).max() < 1e-6, ( p.stats[ "status" ], numpy.abs( m * n - 1 ).max() )
