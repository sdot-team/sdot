import sys, time, numpy
sys.path.insert( 0, __import__( "os" ).path.dirname( __file__ ) )
from sdot import Iterative, OtProblem, SumOfDiracs, Tuning
from cases import case
name, n, seeds, trace = sys.argv[ 1 ], int( sys.argv[ 2 ] ), int( sys.argv[ 3 ] ), len( sys.argv ) > 4
for seed in range( seeds ):
    pb = case( name, n, seed )
    t = time.time()
    p = OtProblem( SumOfDiracs( pb.x ), pb.target.exact ).solve( Iterative( tol = 0.0, max_iter = int( sys.argv[ 5 ] ) if len( sys.argv ) > 5 else 300, on_failure = "ignore", tuning = Tuning( mass_rtol = 1e-3, spread_matrix = True ) ), verbose = trace )
    s = p.stats
    a = numpy.asarray( getattr( p.cell_masses, "value", p.cell_masses ) ).reshape( -1 )
    print( "ROW", name, n, seed, s[ "status" ], "it", s[ "nb_iter" ], "diag", s[ "nb_diag" ], "err", abs( a * n - 1 ).max(), { k: round( float( s[ k ] ), 3 ) for k in ( "t_diag", "t_asm", "t_lin", "t_total" ) }, round( time.time() - t, 1 ), flush = True )
