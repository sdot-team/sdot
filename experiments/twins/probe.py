import errand

# Twins ( exact duplicates, pairs 1e-12 apart ) with a sink, with a periodicity: does every member reach its own mass?

if p := errand.experiment( "probe", case = errand.Param( "all" ) ):
    import numpy, sys
    from sdot.OtProblem import Iterative, OtProblem
    from sdot.distributions.Box import Box
    from sdot.distributions.SumOfDiracs import SumOfDiracs

    def cloud( kind, seed = 3, n = 200 ):
        rng = numpy.random.default_rng( seed )
        pos = rng.uniform( 0.05, 0.95, size = ( n, 2 ) )
        if kind == "dup":
            pos[ 1 ] = pos[ 0 ]
            pos[ [ 7, 9 ] ] = pos[ 4 ]
        else:
            pos[ 1 ] = pos[ 0 ] + 1e-12
            pos[ 9 ] = pos[ 4 ] + numpy.array( [ 1e-12, -2e-12 ] )
        return pos

    from sdot.radial_funcs import RadialExp
    for name, tm, per in ( ( "sink", 0.5, None ), ( "periodic", None, True ), ( "sink+periodic", 0.5, True ), ( "radial", None, None ), ( "straddle", None, True ) ):
        if p.case not in ( "all", name ):
            continue
        for kind in ( "dup", "near" ):
            pos = cloud( kind )
            if name == "straddle":
                pos[ 0 ] = [ 1 - 1e-13, 0.5 ]
                pos[ 1 ] = [ 1e-13, 0.5 ] if kind == "near" else [ 1 - 1e-13, 0.5 ]
            n = len( pos )
            src = SumOfDiracs( pos, target_mass = tm ) if tm is not None else SumOfDiracs( pos )
            try:
                kw = dict( radial_func = RadialExp( 0.05 ) ) if name == "radial" else {}
                plan = OtProblem( src, Box( nb_dims = 2 ), periodicity = per, **kw ).solve( Iterative( tol = 1e-11 ) )
                m = numpy.asarray( plan.cell_masses ).reshape( -1 )
                nu = ( tm or 1.0 ) / n
                err = numpy.abs( m - nu )
                print( f"{ name :14s} { kind :5s} conv={ plan.converged } max_err={ err.max() :.2e} members={ m[ [ 0, 1, 4, 7, 9 ] ] / nu } groups={ plan.stats.get( 'groups' ) } agg={ plan.stats.get( 'aggregation' ) }" )
            except Exception as e:
                print( f"{ name :14s} { kind :5s} RAISED { type( e ).__name__ }: { e }" )
            sys.stdout.flush()

