from errand import test


# GROUPS OF SEEDS ( `PowerDiagram( groups = ... )`, `sdot/groups.py` ): a tree of aggregates, seeds that share one cell and split it
# among themselves -- each plane computed in the frame of the lowest common aggregate of its two seeds, at the scale of that
# aggregate; exact duplicates through their virtual diracs. Checked on the degenerate clouds of `test_SdotPlanNd.py::_degenerate_clouds`
# ( the same moves, and a pair at `1e-12` inside a pair at `1e-5` ), with the double kernel.


def _degenerate_clouds( d, seed ):
    """`{ name: ( positions, groups ) }`: a uniform cloud with seeds moved onto others ( each move relative to the previous
    member, so that a move nests ); `groups` the expected clusters ( `( members, exact )`, `exact`: equal positions ) -- as in
    `test_SdotPlanNd.py`"""
    rng = numpy.random.default_rng( seed )
    n = 400 if d == 2 else 600
    base = rng.uniform( 0.05, 0.95, size = ( n, d ) )
    unit = numpy.ones( d ) / d ** 0.5
    side = numpy.eye( d )[ 0 ]
    def moved( *moves ):
        pos = base.copy()
        groups = []
        for members, offsets in moves:
            for m, prev, off in zip( members[ 1: ], members[ :-1 ], offsets ):
                pos[ m ] = ( pos[ members[ 0 ] ] if off is not None and off.ndim == 1 else pos[ prev ] ) + ( off if off.ndim == 1 else off[ 0 ] )
            groups.append( ( members, all( not numpy.any( off ) for off in offsets ) ) )
            if any( off.ndim == 2 for off in offsets ):              # ( the inner pair is a cluster of its own, nested )
                groups.append( ( members[ 1: ], False ) )
        return pos, groups
    return {
        "exact pair":         moved( ( [ 5, 7 ], [ 0.0 * unit ] ) ),
        "exact triple":       moved( ( [ 3, 11, 29 ], [ 0.0 * unit, 0.0 * unit ] ) ),
        "pair at 1e-9":       moved( ( [ 5, 7 ], [ 1e-9 * unit ] ) ),
        "pair at 1e-12":      moved( ( [ 8, 2 ], [ 1e-12 * unit ] ) ),
        "triple at 1e-10":    moved( ( [ 4, 9, 13 ], [ 1e-10 * unit, 2e-10 * side ] ) ),
        "pair and duplicate": moved( ( [ 1, 6 ], [ 3e-10 * unit ] ), ( [ 12, 15, 30 ], [ 0.0 * unit, 2e-10 * side ] ) ),
        # ( a row `[ off ]`: from the PREVIOUS member -- a pair `1e-12` apart, `1e-5` from the first )
        "nested 1e-5 / 1e-12": moved( ( [ 20, 21, 22 ], [ 1e-5 * unit, 1e-12 * side[ None ] ] ) ),
    }


def _sites( pos ):
    """the smallest index at the same exact position"""
    from sdot.SdotPlanNd import exact_duplicates
    site = numpy.arange( len( pos ) )
    dup, first = exact_duplicates( pos )
    site[ dup ] = first
    return site


if test( "auto_groups_the_seeds_the_doubles_cannot_separate" ):
    import numpy
    from loom.testing import need
    from sdot import PowerDiagram, box_half_spaces
    need( "cpu" )
    # `groups = "auto"` finds every expected cluster ( exact or past the floor of the doubles ) -- and maybe a few ordinary close pairs
    # ( a group is never wrong, its planes are the true ones ). The members TILE the cell of their group -- for a site of exact duplicates, the cell of one seed there ( the diagram without the duplicates ) --
    # every cell is finite and the measures sum to the domain
    for d in ( 2, 3 ):
        bnd = box_half_spaces( [ 0.0 ] * d, [ 1.0 ] * d )
        for name, ( pos, expected ) in _degenerate_clouds( d, 17 ).items():
            n = len( pos )
            pd = PowerDiagram( pos, numpy.zeros( n ), boundaries = bnd, groups = "auto", kernel_dtype = "FP64" )
            found = pd.groups.members()
            rep = numpy.asarray( pd.groups.rep )
            for members, _ in expected:
                assert ( rep[ members ] == rep[ members[ 0 ] ] ).all(), ( d, name, members, found )
            extra = [ g for g in found.values() if not any( set( m ) <= set( g ) for m, _ in expected ) ]
            for g in extra:                              # an extra group: seeds much closer than the spacing ( a long facet counts more )
                assert max( numpy.linalg.norm( pos[ a ] - pos[ b ] ) for a in g for b in g ) < 0.5 * ( 1 / n ) ** ( 1 / d ), ( d, name, g )
            m = numpy.asarray( pd.measures ).reshape( -1 )
            assert numpy.isfinite( m ).all() and ( m >= 0 ).all() and abs( m.sum() - 1 ) < 1e-12, ( d, name, m.sum() )
            site = _sites( pos )
            keep = numpy.flatnonzero( site == numpy.arange( n ) )
            ref = numpy.asarray( PowerDiagram( pos[ keep ], numpy.zeros( len( keep ) ), boundaries = bnd, kernel_dtype = "FP64" ).measures ).reshape( -1 )
            for k, s in enumerate( keep ):
                members = numpy.flatnonzero( site == s )
                assert abs( m[ members ].sum() - ref[ k ] ) < 1e-14, ( d, name, s, m[ members ].sum() - ref[ k ] )
                if len( members ) > 1:                   # each duplicate has a piece of it
                    assert ( m[ members ] > 1e-3 * ref[ k ] ).all(), ( d, name, m[ members ] )
            print( f"  { d }D { name }: { found }" )

    # a cloud without close seeds has no group ( a jittered grid )
    rng = numpy.random.default_rng( 3 )
    pos = ( numpy.stack( numpy.meshgrid( numpy.arange( 17 ), numpy.arange( 17 ) ), axis = -1 ).reshape( -1, 2 ) + 0.5 + rng.uniform( -0.3, 0.3, size = ( 289, 2 ) ) ) / 17
    assert PowerDiagram( pos, boundaries = box_half_spaces( [ 0, 0 ], [ 1, 1 ] ), groups = "auto" ).groups is None


if test( "the_bounded_joins_find_the_tree_of_the_exact_ones" ):
    import numpy
    from sdot import groups as G
    # `find_groups` on clouds whose near neighbours have large components ( lines of seeds, isolated clusters, clusters of
    # clusters, with duplicates ): the joins between components found up to a bound only, and exactly beyond it when an aggregate
    # needs them ( `groups._connect`, a sample of 4 points per component ), give the tree of the exact spanning tree ( the
    # reference: `_BOUNDED = False` )
    rng = numpy.random.default_rng( 7 )
    n = 6000
    ctr = rng.uniform( 0, 1, ( 30, 1, 2 ) )
    blobs = ( ctr + 1e-5 * rng.standard_normal( ( 30, 60, 2 ) ) ).reshape( -1, 2 )
    clouds = {
        "lines": numpy.stack( [ rng.uniform( 0, 1, n ), ( rng.integers( 0, 16, n ) + 0.5 ) / 16 + 1e-4 * rng.standard_normal( n ) ], -1 ),
        "isolated clusters": numpy.r_[ blobs, blobs[ ::9 ] ],
        "clusters of clusters": ( ( ctr + 1e-3 * rng.standard_normal( ( 30, 4, 2 ) ) )[ :, :, None ] + 1e-7 * rng.standard_normal( ( 30, 4, 15, 2 ) ) ).reshape( -1, 2 ),
        "lines 3d": numpy.stack( [ rng.uniform( 0, 1, n ), ( rng.integers( 0, 4, n ) + 0.5 ) / 4 + 1e-4 * rng.standard_normal( n ),
                                   ( rng.integers( 0, 4, n ) + 0.5 ) / 4 + 1e-4 * rng.standard_normal( n ) ], -1 ),
    }
    clouds[ "lines and pairs" ] = numpy.r_[ clouds[ "lines" ], clouds[ "lines" ][ :20 ] + 1e-9 ]
    old = G._SAMPLE
    G._CPP = False                                   # ( the Python reference: its two paths )
    try:
        for name, pos in clouds.items():
            G._BOUNDED = False
            ref = G.find_groups( pos )
            G._BOUNDED, G._SAMPLE = True, 4
            got = G.find_groups( pos )
            assert ( ref is None ) == ( got is None ), name
            if ref is not None:
                for f in ( "parent", "agg_parent", "center", "scale", "outer", "dirs" ):
                    assert numpy.array_equal( getattr( ref, f ), getattr( got, f ) ), ( name, f )
    finally:
        G._SAMPLE, G._BOUNDED, G._CPP = old, True, True


def _linkage_nodes( U, kappa ):
    """the nodes of the single-linkage tree of `U` with `h <= kappa h_parent` ( scipy, the definition ): `{ members: join }`"""
    from scipy.cluster.hierarchy import linkage
    sets, hts, res = [ frozenset( [ i ] ) for i in range( len( U ) ) ], [ 0.0 ] * len( U ), {}
    for a, b, h, _ in linkage( U, "single" ):
        for c in ( int( a ), int( b ) ):
            if len( sets[ c ] ) > 1 and hts[ c ] <= kappa * h:
                res[ sets[ c ] ] = h
        sets.append( sets[ int( a ) ] | sets[ int( b ) ] )
        hts.append( h )
    return res


def _multiscale_cloud( rng, d ):
    """a random multi-scale cloud: a background, clusters ( some holding a copy of part of themselves, shifted alike ), chains,
    aligned triples at 1e-10, duplicates"""
    import numpy as np
    parts = [ rng.uniform( 0, 1, ( int( rng.integers( 0, 400 ) ), d ) ) ]
    for _ in range( int( rng.integers( 0, 6 ) ) ):
        c = rng.uniform( 0, 1, ( int( rng.integers( 1, 12 ) ), 1, d ) )
        s = 10.0 ** -rng.uniform( 1, 11 )
        b = ( c + s * rng.standard_normal( ( len( c ), int( rng.integers( 2, 30 ) ), d ) ) ).reshape( -1, d )
        if rng.uniform() < 0.4:
            s2 = s * 10.0 ** -rng.uniform( 1, 6 )
            b = np.r_[ b, b[ :int( rng.integers( 1, len( b ) + 1 ) ) ] + s2 * rng.standard_normal( ( 1, d ) ) ]
        parts.append( b )
    if rng.uniform() < 0.4:
        t = np.arange( int( rng.integers( 3, 40 ) ) )[ :, None ] * 10.0 ** -rng.uniform( 4, 10 )
        parts.append( ( rng.uniform( 0, 1, ( 3, 1, d ) ) + t[ None ] * rng.standard_normal( d ) ).reshape( -1, d ) )
    if rng.uniform() < 0.4:
        p = rng.uniform( 0, 1, ( 5, 1, d ) )
        parts.append( ( p + np.arange( 3 )[ None, :, None ] * 1e-10 * np.eye( d )[ 0 ] ).reshape( -1, d ) )
    X = np.concatenate( parts ) if sum( map( len, parts ) ) else rng.uniform( 0, 1, ( 5, d ) )
    if rng.uniform() < 0.4 and len( X ):
        X = np.r_[ X, X[ rng.integers( 0, len( X ), int( rng.integers( 1, 20 ) ) ) ] ]
    return X[ rng.permutation( len( X ) ) ]


if test( "the_cpp_separation_is_the_single_linkage_one" ):
    import numpy
    from sdot import groups as G
    from sdot.SdotPlanNd import exact_duplicates
    # `find_groups` in C++ ( `sdot/groups/SeparatedNodes.h`, the default ) gives the nodes of the definition ( scipy's single
    # linkage ) with their joins, and the very tree of the Python reference ( `_CPP = False`, to the bit: the distances are
    # rounded as scipy's k-d tree does, `_dist_fused` ) wherever the reference finds them all -- it misses an aggregate where
    # the near neighbours' graph misses an edge of the spanning tree inside it ( a cluster of pairs shifted alike, below )
    for d in ( 1, 2, 3, 4 ):                         # ( the rounding of the reference's k-d tree, probed )
        G._kd_distances( numpy.zeros( ( 1, d ) ), numpy.ones( ( 1, d ) ) )
        assert G._KD_FMA[ d ] == G._dist_fused( d ), d
    rng = numpy.random.default_rng( 11 )
    clouds = {}
    for d in ( 2, 3 ):
        u = rng.uniform( 0, 1, ( 1500, d ) )
        e = numpy.eye( d )[ 0 ]
        t = numpy.arange( 30 )[ :, None ] * 1e-10
        clouds[ f"duplicates { d }d" ] = numpy.r_[ u, u[ :100 ], u[ :20 ], u[ 300:310 ] + 1e-10 ]
        clouds[ f"chains at 1e-10 { d }d" ] = numpy.r_[ u, ( u[ :8, None ] + t[ None ] * rng.standard_normal( d ) ).reshape( -1, d ) ]
        clouds[ f"aligned triples at 1e-10 { d }d" ] = numpy.r_[ u, ( u[ :12, None ] + numpy.arange( 3 )[ None, :, None ] * 1e-10 * e ).reshape( -1, d ) ]
        clouds[ f"pairs in pairs { d }d" ] = numpy.r_[ u, u[ :40 ] + 1e-5 * e, u[ :40 ] + 1e-12 * e[ ::-1 ], u[ :40 ] + 1e-5 * e + 1e-12 ]
        c = rng.uniform( 0, 1, ( 6, 1, d ) )
        b = ( c + 1e-4 * rng.standard_normal( ( 6, 25, d ) ) ).reshape( -1, d )
        clouds[ f"shifted pairs in clusters { d }d" ] = numpy.r_[ u[ :400 ], b, b + 3e-8 * rng.standard_normal( d ) ]
    mr = numpy.random.default_rng( 11 )              # ( multi-scale clouds; the reference misses aggregates in 144 )
    for i in range( 150 ):
        X = _multiscale_cloud( mr, ( 2, 3, 2, 3, 1, 4 )[ i % 6 ] )
        if i >= 138:
            clouds[ f"multi-scale { i }" ] = X
    clouds[ "two points" ] = numpy.array( [ [ 0.0, 0.0 ], [ 1e-9, 0.0 ] ] )
    clouds[ "three points" ] = numpy.array( [ [ 0.0, 0.0 ], [ 1e-9, 0.0 ], [ 1.0, 1.0 ] ] )
    missed = 0
    for name, pos in clouds.items():
        pos = pos[ rng.permutation( len( pos ) ) ]
        G._CPP = False
        ref = G.find_groups( pos )
        G._CPP = True
        got = G.find_groups( pos )
        dup, first = exact_duplicates( pos )
        site = numpy.arange( len( pos ) )
        site[ dup ] = first
        U = pos[ site == numpy.arange( len( pos ) ) ]
        if len( U ) < 3:
            assert ( ref is None ) == ( got is None ), name
            continue
        truth = _linkage_nodes( U, G.KAPPA )
        inner, par, joins, _ = G._separated_cpp( U, G.KAPPA )
        mem = [ [] for _ in joins ]
        for p in numpy.flatnonzero( inner >= 0 ):
            a = inner[ p ]
            while a >= 0:
                mem[ a ].append( p )
                a = par[ a ]
        cpp = { frozenset( m ): j for m, j in zip( mem, joins ) }
        assert set( cpp ) == set( truth ), name
        assert all( abs( cpp[ s ] - truth[ s ] ) <= 1e-15 * truth[ s ] for s in truth ), name
        aflat, aoff, pj, _ = G._separated_nodes( U, G.KAPPA )
        py = { frozenset( aflat[ aoff[ a ]:aoff[ a + 1 ] ].tolist() ) for a in range( len( aoff ) - 1 ) }
        if py == set( truth ):
            assert ( ref is None ) == ( got is None ), name
            for f in ( "parent", "agg_parent", "center", "scale", "outer", "dirs" ):
                assert ref is None or numpy.array_equal( getattr( ref, f ), getattr( got, f ) ), ( name, f )
        else:
            assert py < set( truth ), name           # ( the reference only misses some )
            missed += 1
    assert missed >= 1                               # ( the multi-scale cloud 144 at least )


if test( "the_kernel_cuts_the_groups_as_the_oracle" ):
    import numpy
    from loom.testing import need
    from sdot import PowerDiagram, box_half_spaces
    need( "cpu" )
    # the same planes as the Python oracle ( `PowerDiagram.cell( i )`, one call per cut ), on both storages, in 2D and 3D: a site of
    # four duplicates with weights that differ ( they move its virtual split ), a pair, a close pair grouped, an aggregate nested in
    # an aggregate with a duplicate in it
    from sdot.groups import Groups, find_groups
    rng = numpy.random.default_rng( 1 )
    for d in ( 2, 3 ):
        n = 30
        pos = rng.uniform( 0.1, 0.9, size = ( n, d ) )
        pos[ 1 ] = pos[ 0 ]
        pos[ [ 7, 9, 11 ] ] = pos[ 4 ]
        pos[ 13 ] = pos[ 12 ] + 1e-4
        pos[ 16 ] = pos[ 15 ] + 3e-3
        pos[ 17 ] = pos[ 16 ] + 2e-6
        pos[ 18 ] = pos[ 17 ]
        w = rng.uniform( -0.01, 0.01, size = n )
        w[ 16 ] = w[ 15 ] + 1e-4                         # ( the inner weights at the scale of their aggregates )
        w[ 17 ] = w[ 16 ] + 1e-10
        g = Groups.nested( [ [ 0, 1 ], [ 4, 7, 9, 11 ], [ 12, 13 ], [ 15, [ 16, 17, 18 ] ] ], pos )
        assert g.depth == 3, g
        bnd = box_half_spaces( [ 0.0 ] * d, [ 1.0 ] * d )
        for acc in ( None, "plain" ):
            pd = PowerDiagram( pos, w, boundaries = bnd, groups = g, accelerator = acc, kernel_dtype = "FP64" )
            m = numpy.asarray( pd.measures ).reshape( -1 )
            oracle = numpy.array( [ float( numpy.asarray( pd.cell( i ).measure ).reshape( -1 )[ 0 ] ) for i in range( n ) ] )
            assert numpy.abs( m - oracle ).max() < 1e-14, ( d, acc, numpy.abs( m - oracle ).max() )
            # the cells drawn are the same as the measured ones
            cells = pd.cells
            vol = numpy.asarray( cells.measure ).reshape( -1 )
            assert numpy.abs( vol - m ).max() < 1e-14, ( d, acc )


if test( "a_close_pair_tends_to_the_split_of_its_virtual_diracs" ):
    import numpy
    from loom.testing import need
    from sdot import PowerDiagram, box_half_spaces
    need( "cpu" )
    # THE CONVENTION IS A LIMIT: two diracs at `p +- delta u` ( an ordinary diagram ) tend, as `delta -> 0`, to the exact duplicates
    # whose virtual diracs are `p +- r u` ( any `r`: the split does not depend on it ) -- and, with weights, to virtual weights
    # scaled by `r / delta`
    from sdot.groups import Groups
    rng = numpy.random.default_rng( 5 )
    for d in ( 2, 3 ):
        n = 20
        base = rng.uniform( 0.1, 0.9, size = ( n, d ) )
        u = rng.normal( size = d )
        u /= numpy.linalg.norm( u )
        bnd = box_half_spaces( [ 0.0 ] * d, [ 1.0 ] * d )
        gap = 0.003                                      # a weight gap of the pair, at the scale of the virtual diracs
        for r in ( 0.01, 0.2 ):
            pos = base.copy()
            pos[ 1 ] = pos[ 0 ]
            dirs = numpy.zeros( ( n, d ) )
            dirs[ 0 ], dirs[ 1 ] = - u, u
            w = numpy.zeros( n )
            w[ 1 ] = gap
            g = Groups.nested( [ [ 0, 1 ] ], pos, radius = r, dirs = dirs )
            grouped = numpy.asarray( PowerDiagram( pos, w, boundaries = bnd, groups = g, kernel_dtype = "FP64" ).measures ).reshape( -1 )
            for delta in ( 1e-5, 1e-7 ):
                near = base.copy()
                near[ 0 ] -= delta * u
                near[ 1 ] = base[ 0 ] + delta * u
                wn = numpy.zeros( n )
                wn[ 1 ] = gap * delta / r
                m = numpy.asarray( PowerDiagram( near, wn, boundaries = bnd, kernel_dtype = "FP64" ).measures ).reshape( -1 )
                err = numpy.abs( m - grouped ).max()
                assert err < 20 * delta, ( d, r, delta, err )
                print( f"  { d }D r = { r }, delta = { delta :g}: { err :.1e}" )


if test( "groups_derive_like_seeds" ):
    import numpy
    from loom.testing import check_grad, need, need_autodiff
    from sdot import AaBsp, PowerDiagram, box_half_spaces
    from sdot.distributions.Image import Image
    from sdot.groups import Groups, find_groups
    need( "cpu" )
    need_autodiff()
    # the measures and the moments of a grouped diagram against the positions ( of the SITES: the members of a site of duplicates
    # move together, where the cells are differentiable ), the weights ( the outer ones and the virtual ones of the duplicates )
    # and the density; a close pair is grouped at `1e-3` ( a finite difference must stay far below its gap ), and nested
    rng = numpy.random.default_rng( 0 )
    for d in ( 2, 3 ):
        n = 12
        pos = rng.uniform( 0.1, 0.9, size = ( n, d ) )
        pos[ 1 ] = pos[ 0 ]
        pos[ [ 7, 9 ] ] = pos[ 4 ]
        pos[ 3 ] = pos[ 2 ] + 1e-3
        pos[ 5 ] = pos[ 3 ] + 3e-2
        w = rng.uniform( -0.01, 0.01, size = n )
        g = Groups.nested( [ [ 0, 1 ], [ 4, 7, 9 ], [ 5, [ 2, 3 ] ] ], pos )
        sites = numpy.unique( g.site )
        expand = lambda ps: ps[ numpy.searchsorted( sites, g.site ) ]
        bnd = box_half_spaces( [ 0.0 ] * d, [ 1.0 ] * d )
        tight = dict( eps = 1e-6, rtol = 1e-6, atol = 1e-9 )
        dists = [ None ] if d == 3 else [ None, Image( rng.uniform( 0.5, 1.5, size = ( 3, 3 ) ), frame = [ 1.0, 1.0 ] ) ]
        for dist in dists:
            for k in ( None, *range( d + 2 ) ):
                def f( ps, q ):
                    pd = PowerDiagram( expand( ps ), q, boundaries = bnd, groups = g, kernel_dtype = "FP64", distribution = dist )
                    return pd.measures if k is None else pd.moment( k )
                check_grad( f, pos[ sites ], w, seed = 3 + ( 0 if k is None else k ), **tight )
        # the tree, the weights traced alone
        tree = AaBsp( pos, w )
        f = lambda q: PowerDiagram( pos, q, boundaries = bnd, groups = g, kernel_dtype = "FP64", accelerator = tree ).measures
        check_grad( f, w, seed = 7, **tight )

    # ( calls jax itself: under another framework, only the generic part above runs )
    from loom.drivers import framework_defaults
    if str( framework_defaults.framework() ) == "jax":
        # ONE duplicate moved alone is not differentiable ( the cells around see its site through planes that coincide ): its share is
        # the mean of the one-sided derivatives -- each member of the site the same column, the sum that of the site moved as a whole
        import jax, jax.numpy as jnp
        n = 12
        pos = rng.uniform( 0.1, 0.9, size = ( n, 2 ) )
        pos[ 1 ] = pos[ 0 ]
        w = rng.uniform( -0.01, 0.01, size = n )
        g = find_groups( pos )
        bnd = box_half_spaces( [ 0.0 ] * 2, [ 1.0 ] * 2 )
        meas = lambda p: ( lambda m: jnp.asarray( getattr( m, "raw", m ) ) )( PowerDiagram( p, w, boundaries = bnd, groups = g, kernel_dtype = "FP64" ).measures )
        J = numpy.asarray( jax.jacrev( meas )( jnp.asarray( pos ) ) )
        rows = [ i for i in range( n ) if i not in ( 0, 1 ) ]             # the cells around ( the members see their own virtual planes )
        assert numpy.abs( J[ rows, 0 ] - J[ rows, 1 ] ).max() < 1e-12
        e = numpy.zeros( ( n, 2 ) )
        e[ [ 0, 1 ], 0 ] = 1e-7
        fd = ( numpy.asarray( meas( jnp.asarray( pos + e ) ) ) - numpy.asarray( meas( jnp.asarray( pos - e ) ) ) ) / 2e-7
        assert numpy.abs( fd - J[ :, 0, 0 ] - J[ :, 1, 0 ] ).max() < 1e-6, numpy.abs( fd - J[ :, 0, 0 ] - J[ :, 1, 0 ] ).max()


if test( "a_sink_keeps_the_balls_on_the_true_positions" ):
    import numpy
    from loom.testing import need
    from sdot import PowerDiagram, box_half_spaces
    need( "cpu" )
    # partial transport: the members of a site integrate in the ball of their site ( the virtual diracs only split the cell ), so they
    # tile what one seed there would get
    rng = numpy.random.default_rng( 4 )
    n = 40
    pos = rng.uniform( 0.1, 0.9, size = ( n, 2 ) )
    pos[ 1 ] = pos[ 0 ]
    pos[ [ 7, 9, 11 ] ] = pos[ 4 ]
    w = 0.01 + rng.uniform( -1e-4, 1e-4, size = n )     # ( close to equal: each seed lies in its cell, each member's ball meets its piece )
    w[ 1 ] = w[ 0 ]
    w[ [ 7, 9, 11 ] ] = w[ 4 ]
    bnd = box_half_spaces( [ 0, 0 ], [ 1, 1 ] )
    pd = PowerDiagram( pos, w, boundaries = bnd, groups = "auto", kernel_dtype = "FP64", sink_weight = 0.0 )
    m = numpy.asarray( pd.measures ).reshape( -1 )
    keep = [ i for i in range( n ) if i not in ( 1, 7, 9, 11 ) ]
    ref = numpy.asarray( PowerDiagram( pos[ keep ], w[ keep ], boundaries = bnd, kernel_dtype = "FP64", sink_weight = 0.0 ).measures ).reshape( -1 )
    assert abs( m[ [ 0, 1 ] ].sum() - ref[ 0 ] ) < 1e-14 and abs( m[ [ 4, 7, 9, 11 ] ].sum() - ref[ keep.index( 4 ) ] ) < 1e-14
    assert ( m[ [ 0, 1, 4, 7, 9, 11 ] ] > 0 ).all(), m


if test( "groups_run_under_jit_and_refuse_what_they_cannot_read" ):
    import numpy
    import pytest
    from loom.testing import need, need_autodiff
    from sdot import PowerDiagram, box_half_spaces
    from sdot.groups import find_groups
    need( "cpu" )
    need( "jax" )                                   # ( the test calls jax itself )
    import jax, jax.numpy as jnp
    rng = numpy.random.default_rng( 2 )
    n = 20
    pos = rng.uniform( 0.1, 0.9, size = ( n, 2 ) )
    pos[ 1 ] = pos[ 0 ]
    w = numpy.zeros( n )
    bnd = box_half_spaces( [ 0, 0 ], [ 1, 1 ] )
    g = find_groups( pos )
    eager = numpy.asarray( PowerDiagram( pos, w, boundaries = bnd, groups = g, kernel_dtype = "FP64" ).measures ).reshape( -1 )
    jitted = jax.jit( lambda p: ( lambda m: getattr( m, "raw", m ) )( PowerDiagram( p, w, boundaries = bnd, groups = g, kernel_dtype = "FP64" ).measures ) )( jnp.asarray( pos ) )
    assert numpy.abs( numpy.asarray( jitted ).reshape( -1 ) - eager ).max() < 1e-14
    # `"auto"` reads the positions: not under a trace
    with pytest.raises( ValueError, match = "readable" ):
        jax.jit( lambda p: PowerDiagram( p, w, boundaries = bnd, groups = "auto" ).measures.raw )( jnp.asarray( pos ) )
    # with a periodicity: the members tile the cell of their site ( the diagram without the duplicate )
    from sdot.distributions.Box import Box
    per = numpy.asarray( PowerDiagram( pos, w, distribution = Box( nb_dims = 2 ), groups = g, periodicity = True, kernel_dtype = "FP64" ).measures ).reshape( -1 )
    ref = numpy.asarray( PowerDiagram( pos[ 1: ], w[ 1: ], distribution = Box( nb_dims = 2 ), periodicity = True, kernel_dtype = "FP64" ).measures ).reshape( -1 )
    assert abs( per[ :2 ].sum() - ref[ 0 ] ) < 1e-14 and numpy.abs( per[ 2: ] - ref[ 1: ] ).max() < 1e-14 and ( per[ :2 ] > 0 ).all()
    # an exact duplicate outside the group of its position
    from sdot.groups import Groups
    with pytest.raises( ValueError, match = "same position" ):
        PowerDiagram( pos, w, boundaries = bnd, groups = [ [ 0, 2 ] ] )


if test( "the_frozen_levels_read_the_backend_rows" ):
    import numpy
    from loom.testing import need, need_autodiff
    from sdot import PowerDiagram, box_half_spaces
    from sdot.groups import TreeSystem, find_groups
    need( "cpu" )
    need( "jax" )                                   # ( the test calls jax itself )
    import jax, jax.numpy as jnp
    # `TreeSystem.from_rows` ( the backend's rows, gathers: what a `jit` takes ) is the system of the host's rows, its step the
    # same to the rounding -- eagerly and inside a `jit`, on every degenerate cloud ( the nested one couples its levels )
    bnd = box_half_spaces( [ 0, 0 ], [ 1, 1 ] )
    rng = numpy.random.default_rng( 4 )
    for name, ( pos, _ ) in _degenerate_clouds( 2, 31 ).items():
        n = len( pos )
        g = find_groups( pos )
        mem = numpy.flatnonzero( g.parent >= 0 )
        w = 1e-4 * rng.normal( size = n )
        w[ mem ] = w[ g.rep[ mem ] ]                     # ( the outer weights of a root's members are one: its own )
        pd = lambda w: PowerDiagram( pos, w, boundaries = bnd, groups = g, kernel_dtype = "FP64" )
        ref = TreeSystem( g, mem, *pd( w ).hessian_rows( items = mem ) )
        b = rng.normal( size = n )
        D = rng.normal( size = n ) * ref.root_slot
        want = ref.step( b, D )
        def step( w, b, D ):
            ts = TreeSystem.from_rows( g, mem, *pd( w ).hessian_rows( items = mem, host = False ) )
            return ts.step( b, D )
        args = [ jnp.asarray( v ) for v in ( w, b, D ) ]
        for got in ( step( *args ), jax.jit( step )( *args ) ):
            err = numpy.abs( numpy.asarray( got ) - want ).max()
            assert err < 1e-10 * numpy.abs( want ).max(), ( name, err )
        # the slots of given weights, the same through gathers
        sv, av = numpy.zeros( n ), numpy.zeros( g.nb_aggregates )
        sv[ mem ], av[ : ] = rng.normal( size = len( mem ) ), rng.normal( size = g.nb_aggregates )
        x = ref.slots_of( w, sv, av )
        assert numpy.abs( numpy.asarray( jax.jit( lambda w, s, a: ref.slots_of( w, s, a ) )( *[ jnp.asarray( v ) for v in ( w, sv, av ) ] ) ) - x ).max() < 1e-15, name


def _twin_clouds( seed = 3, n = 200 ):
    """`{ name: positions }` in the unit square: an exact pair and an exact triple, or two pairs `1e-12` apart"""
    rng = numpy.random.default_rng( seed )
    base = rng.uniform( 0.05, 0.95, size = ( n, 2 ) )
    dup, near = base.copy(), base.copy()
    dup[ 1 ] = dup[ 0 ]
    dup[ [ 7, 9 ] ] = dup[ 4 ]
    near[ 1 ] = near[ 0 ] + 1e-12
    near[ 9 ] = near[ 4 ] + numpy.array( [ 1e-12, -2e-12 ] )
    return { "exact duplicates": dup, "pairs at 1e-12": near }


def _on_card():
    import loom
    return bool( getattr( loom.resolved_device(), "is_cuda_gpu", False ) )


if test( "a_sink_splits_the_twins_in_the_solve" ):
    import numpy
    from sdot.OtProblem import Iterative, OtProblem
    from sdot.distributions.Box import Box
    from sdot.distributions.SumOfDiracs import SumOfDiracs
    # partial transport ( a sink ): the tree of aggregates gives every twin its own mass, as without a sink -- on the CPU ( the
    # sink its node 0 ) as on the card ( the sink one more unknown of the host's blocks, `gpu/Newton2D.cuh` )
    for name, pos in _twin_clouds().items():
        n, tm = len( pos ), 0.5
        pb = OtProblem( SumOfDiracs( pos, target_mass = tm ), Box( nb_dims = 2 ) )
        p = pb.solve( Iterative( tol = 1e-11 ) )
        assert p.converged, ( name, p.stats[ "status" ] )
        m = numpy.asarray( p.cell_masses ).reshape( -1 )
        assert numpy.abs( m - tm / n ).max() < 1e-11, ( name, numpy.abs( m - tm / n ).max() )      # ( the tolerance; the floor: ~1e-9 )
        assert "groups" in p.stats[ "groups" ], p.stats[ "groups" ]
        # ... and each member at its own mass when the masses differ
        nu = numpy.linspace( 1, 2, n )
        p = OtProblem( SumOfDiracs( pos, nu, target_mass = tm ), Box( nb_dims = 2 ) ).solve( Iterative( tol = 1e-11 ) )
        assert p.converged, ( name, "masses", p.stats[ "status" ] )
        want = tm * nu / nu.sum()
        err = numpy.abs( numpy.asarray( p.cell_masses ).reshape( -1 ) - want ).max()
        assert err < 1e-11, ( name, "masses", err )


if test( "a_periodicity_splits_the_twins" ):
    import numpy
    from sdot.OtProblem import Iterative, OtProblem
    from sdot.distributions.Box import Box
    from sdot.distributions.SumOfDiracs import SumOfDiracs
    # a torus: the tree of the folded seeds ( their images are ordinary seeds for the members ), every twin its own mass -- the
    # duplicates were given 0 and twice the mass, the pairs left at the floor of the doubles ( ~1e-6 )
    for name, pos in _twin_clouds().items():
        for tm in ( None, 0.5 ):
            n = len( pos )
            src = SumOfDiracs( pos ) if tm is None else SumOfDiracs( pos, target_mass = tm )
            p = OtProblem( src, Box( nb_dims = 2 ), periodicity = True ).solve( Iterative( tol = 1e-11 ) )
            assert p.converged, ( name, tm, p.stats[ "status" ] )
            nu = ( tm or 1.0 ) / n
            err = numpy.abs( numpy.asarray( p.cell_masses ).reshape( -1 ) - nu ).max()
            assert err < 1e-11, ( name, tm, err, p.stats.get( "groups" ) )       # ( the tolerance; the floor: ~1e-9 )


if test( "a_group_across_the_edge_of_the_fold_stays_in_one_piece" ):
    import numpy
    from loom.testing import need
    from sdot.OtProblem import Iterative, OtProblem
    from sdot.distributions.Box import Box
    from sdot.distributions.SumOfDiracs import SumOfDiracs
    from sdot.groups import find_periodic_groups
    from sdot.periodicity import setup_for
    from sdot import box_half_spaces
    need( "cpu" )
    # two seeds `2e-13` apart through the torus only: the folding puts them on either side of the square. Found on the seeds moved
    # by half a period, folded in one piece ( the map of their representative, a member a little outside the square ), and solved
    # as any group: each its own mass
    pos = next( iter( _twin_clouds().values() ) ).copy()[ 10: ]
    pos[ 0 ], pos[ 1 ] = [ 1 - 1e-13, 0.5 ], [ 1e-13, 0.5 ]
    n = len( pos )
    ps, _ = setup_for( pos, box_half_spaces( [ 0, 0 ], [ 1, 1 ] ), True )
    g, straddling = find_periodic_groups( pos, ps )
    assert straddling == 1 and g.members() == { 0: [ 0, 1 ] }, ( straddling, g.members() )
    assert find_periodic_groups( pos[ 2: ], ps ) == ( None, 0 )
    p = OtProblem( SumOfDiracs( pos ), Box( nb_dims = 2 ), periodicity = True ).solve( Iterative( tol = 1e-11 ) )
    assert p.converged, p.stats[ "status" ]
    m = numpy.asarray( p.cell_masses ).reshape( -1 )
    assert numpy.abs( m - 1 / n ).max() < 1e-11, numpy.abs( m - 1 / n ).max()
    assert "fold" in p.stats[ "groups" ], p.stats[ "groups" ]
    # the barycentres unfolded to the frame of each seed as given: the two pieces on either side of the edge
    bar = numpy.asarray( p.barycenters ).reshape( n, 2 )
    assert bar[ 0, 0 ] > 0.5 and bar[ 1, 0 ] < 0.5, bar[ :2 ]


if test( "a_radial_integrand_splits_the_twins_after_the_aggregation" ):
    import numpy
    from loom.testing import need
    from sdot.OtProblem import Iterative, OtProblem
    from sdot.distributions.Box import Box
    from sdot.distributions.SumOfDiracs import SumOfDiracs
    from sdot.radial_funcs import RadialExp
    need( "cpu" )
    # `radial_func`: the solver aggregates ( its tree does not know the radial factor ), then `_split_groups` splits each cluster
    # in a grouped diagram with the factor -- whose members integrate it with the outer weight of their root ( the virtual
    # weights only split the cell: the pieces of a site tile the merged cell ). Every member its own mass
    for name, pos in _twin_clouds().items():
        n = len( pos )
        p = OtProblem( SumOfDiracs( pos ), Box( nb_dims = 2 ), radial_func = RadialExp( 0.05 ) ).solve( Iterative( tol = 1e-11 ) )
        assert p.converged, ( name, p.stats[ "status" ] )
        m = numpy.asarray( p.cell_masses ).reshape( -1 )
        assert numpy.abs( m - 1 / n ).max() < 1e-11, ( name, numpy.abs( m - 1 / n ).max() )
        assert "split to" in p.stats[ "groups" ], p.stats[ "groups" ]


def _chain_cloud( N = 400, h = 1e-8, row = True, x0 = 0.5, seed = 5 ):
    """a CHAIN of `N` seeds `h` apart ( `1e-8` ) among 2000 uniform ones, with rows of seeds along it at `2000 h`, as far apart ( `row`: the
    chain's length is not small against its join, it is EXTENDED ), and a pair `1e-15` apart on its 6th seed ( an aggregate nested
    in it )"""
    rng = numpy.random.default_rng( seed )
    bg = rng.uniform( 0.02, 0.98, ( 2000, 2 ) )
    bg = bg[ numpy.abs( bg[ :, 1 ] - 0.5003 ) > 1e-3 ]
    chain = numpy.stack( [ x0 + h * numpy.arange( N ), numpy.full( N, 0.5003 ) ], -1 )
    parts = [ bg, chain, chain[ 5:6 ] + [ 0, 1e-15 ] ]
    if row:
        dl = 2000 * h
        xs = x0 + dl * numpy.arange( -2, 3 )
        parts += [ numpy.stack( [ xs, numpy.full( 5, 0.5003 + dl ) ], -1 ), numpy.stack( [ xs, numpy.full( 5, 0.5003 - dl ) ], -1 ) ]
    return numpy.concatenate( parts ), len( bg )


if test( "a_chain_is_an_extended_aggregate" ):
    import numpy
    from sdot import groups as G
    from sdot.periodicity import setup_for
    from sdot import box_half_spaces
    # a chain `1e-8` apart is ONE aggregate ( its linkage height passes `kappa` ), EXTENDED when its length is not small against its
    # join ( `KAPPA_D` ): with rows of seeds at its length, but not alone among seeds `2e-2` apart; the nested pair is not
    for row in ( True, False ):
        pos, nb = _chain_cloud( row = row )
        g = G.find_groups( pos )
        top = numpy.flatnonzero( g.agg_parent < 0 )
        assert len( top ) == 1 and g.depth == 2, g
        a = top[ 0 ]
        assert abs( g.extent[ a ] - 399e-8 ) < 1e-11, g.extent[ a ]
        assert g.extended[ a ] == row and not g.extended[ g.agg_parent >= 0 ].any(), ( row, g.extended )
    # the periodic variant: the chain across the edge of the fold, found folded in one piece, extended as well
    pos, nb = _chain_cloud( x0 = 1 - 200e-8 )
    pos = pos % 1.0
    ps, _ = setup_for( pos, box_half_spaces( [ 0, 0 ], [ 1, 1 ] ), True )
    g, straddling = G.find_periodic_groups( pos, ps )
    assert straddling >= 1 and g is not None, ( straddling, g )
    big = numpy.argmax( numpy.bincount( g.parent[ g.parent >= 0 ], minlength = g.nb_aggregates ) )
    assert g.extended[ big ] and abs( g.extent[ big ] - 399e-8 ) < 1e-11, ( g.extended, g.extent[ big ] )


if test( "a_chain_is_solved_in_true_weights_without_a_dense_block" ):
    import numpy, time
    from sdot.OtProblem import Iterative, OtProblem
    from sdot.distributions.Box import Box
    from sdot.distributions.SumOfDiracs import SumOfDiracs
    # a tree of more than 256 inner slots ( a chain of 400 seeds `1e-8` apart, extended ) is dissolved for the linear solve
    # ( `sdotplan/Groups.h::make_linear_view` ): its children's true weights in the root level, the nested pair still a dense
    # block, the frames kept for the diagram -- every seed at its mass, as plain seeds would be
    for row in ( True, False ):
        pos, nb = _chain_cloud( row = row )
        n = len( pos )
        p = OtProblem( SumOfDiracs( pos ), Box( nb_dims = 2 ) ).solve( Iterative( tol = 1e-11 ) )
        assert p.converged, ( row, p.stats[ "status" ] )
        m = numpy.asarray( p.cell_masses ).reshape( -1 )
        assert numpy.abs( m - 1 / n ).max() < 1e-11, ( row, numpy.abs( m - 1 / n ).max() )
        assert "groups" in p.stats[ "groups" ], p.stats[ "groups" ]


if test( "boruvka_stops_when_the_other_components_are_settled" ):
    import numpy
    from sdot.groups import _boruvka
    # a component near the largest one, a lone point beyond `cutoff`: the first round merges the near one and settles the lone
    # point ( nothing within `cutoff` ), so the second round has no point to query -- it used to index an empty sort
    X = numpy.array( [ [ 0, 0 ], [ 0.1, 0 ], [ 0, 0.1 ], [ 0.3, 0 ], [ 0.4, 0 ], [ 5, 5 ] ], dtype = float )
    a, b, l = _boruvka( X, numpy.array( [ 0, 0, 0, 1, 1, 2 ] ), 3, 1, cutoff = 1.0 )
    assert sorted( zip( a.tolist(), b.tolist() ) ) in ( [ ( 3, 1 ) ], [ ( 1, 3 ) ] ), ( a, b )
    assert numpy.allclose( l, 0.2 )
