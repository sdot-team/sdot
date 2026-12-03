"""the cases of tests/test_SumOfDiracsOnAGrid.py `the_grid_solver_takes_sharp_targets` / `_masses`, per `robust` ( not committed )"""
import os, sys


def main( robusts = "0,1,2,4,63", trace = "1", which = "targets,masses" ):
    import numpy
    if trace != "0":
        os.environ[ "SDOT_SOLVE_TRACE" ] = "1"
    from sdot.OtProblem import OtProblem, Iterative, Tuning
    from sdot.distributions.Image import Image
    from sdot.distributions.SumOfGaussians import SumOfGaussians
    from sdot.distributions.SumOfDiracsOnAGrid import SumOfDiracsOnAGrid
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
    for rb in robusts.split( "," ):
        os.environ[ "SDOT_GRID_ROBUST" ] = rb
        if "targets" in which:
            v = rings( q[ :, None ], q[ None, : ], 0.7 * h )
            img = Image( values = numpy.stack( [ v[ :-1, :-1 ], v[ :-1, 1: ], v[ 1:, :-1 ], v[ 1:, 1: ] ], -1 ), degree = 1 )
            src = SumOfDiracsOnAGrid( ( N, N ), weights = rings( p[ :, None ], p[ None, : ], 0.0 ).reshape( -1 ) )
            s = OtProblem( src, img ).solve( Iterative( tol = 1e-3 / N ** 2, max_iter = 100, on_failure = "ignore", tuning = Tuning( grid_solver = "dedicated" ) ) ).stats
            print( "TARGETS robust", rb, { k: s[ k ] for k in ( "status", "nb_iter", "nb_diag", "nb_backtracks", "residual", "t_total" ) }, flush = True )
        if "masses" in which:
            u = ( numpy.arange( N ) + 0.5 ) / N
            r = numpy.hypot( u[ :, None ] - 0.5, u[ None, : ] - 0.5 )
            m = numpy.exp( -( ( r - 0.3 ) / 0.02 ) ** 2 ) + 1e-3
            m = ( m / m.sum() ).ravel()
            tg = SumOfGaussians( numpy.array( [ [ 0.5, 0.5 ] ] ), numpy.array( [ 0.2 ] ), support_box = ( [ 0.0, 0.0 ], [ 1.0, 1.0 ] ) )
            s = OtProblem( SumOfDiracsOnAGrid( ( N, N ), weights = m ), tg ).solve( Iterative( tol = 1e-9, on_failure = "ignore", tuning = Tuning( grid_solver = "dedicated" ) ) ).stats
            print( "MASSES robust", rb, { k: s[ k ] for k in ( "status", "nb_iter", "nb_diag", "nb_backtracks", "residual", "t_total" ) }, flush = True )


if __name__ == "__main__":
    main( *sys.argv[ 1: ] )
