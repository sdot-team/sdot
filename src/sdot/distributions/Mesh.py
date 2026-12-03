import numpy

from loom.tensor import Axis, CtShapeVar, IntTensor, RealTensor, ShapeVar
from loom.util import ComputedAttribute

from ._bvh import build_bvh
from .Distribution import Distribution


class Mesh( Distribution ):
    """A piecewise linear density on a mesh of simplices ( triangles in 2D, tetrahedra in 3D ), zero outside.

    `nodes` `[ nb_nodes, d ]`, `simplices` `[ nb_simplices, d + 1 ]` ( indices of nodes ). `values`: `[ nb_nodes ]` for a
    continuous density ( one value per node ), or `[ nb_simplices, d + 1 ]` for a density discontinuous between simplices
    ( one value per corner of each simplex: zeros make a hole ). Constant by default. Differentiable with respect to
    `values`. `degree = 0`: a density CONSTANT on each simplex, the mean of its corner values ( what partial transport takes in
    3D: `PowerDiagram( sink_weight = ... )` ).

    = Internals

    A PIECEWISE LINEAR density on a mesh of simplices, DISCONTINUOUS between them ( DG1 ): one value per corner of each simplex.

        rho( x ) = sum_i lambda_i( x ) values( e, i )      for x in the simplex e ( barycentric coordinates ),
                 = 0                                       outside the mesh.

    `nodes` is `[ nb_nodes, d ]`, `simplices` `[ nb_elems, d + 1 ]` ( indices of nodes ) -- triangles in 2D, tetrahedra in
    3D: the simplices of the dimension of the space. `values` is `[ nb_elems, d + 1 ]` ( a value per corner: a hole is a set of
    simplices whose values are zero ), or `[ nb_nodes ]` for a CONTINUOUS density ( P1: the value of the node at each corner );
    one is all by default. The total mass is exact, `sum_e |e| mean( values( e ) )`, and normalizing is a division, so autodiff
    goes through it.

    = The width continuation

    The solver's continuation of a mesh is C++ ( `sdotplan/convolved/Mesh.h`, `MeshPath.h` ): at the width `s`, the mixture
    `( 1 - t ) A_k rho + t c 1_H`, `A_k` the corner averages ( `sdot.corner_averages`, `spread( k )` here: the values spread on the
    mesh itself, the mass and the positivity kept ) and `H` the CONVEX ENVELOPE of the support, stored here once ( `envelope_data`,
    `_envelope_data`: the convex hull of the simplices with mass, covered by simplices, with their hierarchy -- empty when the support
    is convex; the box of the mesh under a periodicity, `periodized` ). A seed in a hole or in a concavity has mass as soon as `t > 0`.

    = How a cell meets it

    The cell is cut by each simplex it meets: a piece is `cell INTERSECT simplex`, on which the density is AFFINE and
    integrated exactly ( `src/sdot/include/sdot/Mesh.h`). The simplices a cell meets are found in a bounding volume hierarchy
    built here, on the host, once ( `_bvh.py` ): the simplices are stored in the order of its leaves, `bvh_*` is the tree, and the
    cell's own box is all the query there is.

    = The support

    The box of the mesh, widened by `MARGIN` ( `bounding_half_spaces` ): the mesh itself is not convex in general, and what lies
    in the box without being in the mesh has a zero density -- a cell there has no mass. The margin keeps the border of the mesh
    away from the border of the domain, so that moving a seed moves the facets across the border of the mesh smoothly.
    """

    MARGIN           = 0.1
    affine_on_pieces = True                   # ( partial transport: `PowerDiagram( sink_weight = ... )`, `integration/InBall.h` )

    @property
    def constant_on_pieces( self ):
        """( partial transport in 3D: `integration/InBall3.h` )"""
        return int( self.degree.value ) == 0

    nb_nodes         : ShapeVar
    nb_elems         : ShapeVar
    nb_corners       : ShapeVar
    nb_bnodes        : ShapeVar
    nb_links         : ShapeVar
    nb_env           : ShapeVar
    nb_dims          : CtShapeVar
    degree           : CtShapeVar             # 0: a constant per simplex ( the mean of its corners ), 1: affine ( DG1 )

    num_node         : Axis[ "nb_nodes" ]
    num_elem         : Axis[ "nb_elems" ]
    num_corner       : Axis[ "nb_corners" ]
    num_bnode        : Axis[ "nb_bnodes" ]
    num_link         : Axis[ "nb_links" ]
    num_env          : Axis[ "nb_env" ]
    dim              : Axis[ "nb_dims" ]

    nodes            : RealTensor[ "num_node", "dim" ]
    values           : RealTensor[ "num_elem", "num_corner" ]                 # DG1: a value per corner of each simplex
    simplices        : IntTensor[ "num_elem", "num_corner", dict( size = 32 ) ]
    grads            : RealTensor[ "num_elem", "num_corner", "dim" ]          # the gradients of the barycentric coordinates
    corner_weights   : RealTensor[ "num_elem", "num_corner" ]                 # `|e| / ( d + 1 )`: `mass = sum( values * corner_weights )`
    bvh_lo           : RealTensor[ "num_bnode", "dim" ]
    bvh_hi           : RealTensor[ "num_bnode", "dim" ]
    bvh_links        : IntTensor[ "num_bnode", "num_link", dict( size = 32 ) ]  # left, right, begin, end
    envelope_data    : RealTensor[ "num_env" ]                                # the convex envelope, packed ( `_envelope_data` )

    current_mass     : ComputedAttribute[ RealTensor, ( "values", ) ]

    cuts_pieces = True

    def __new__( cls, nodes = None, simplices = None, *args, **kwargs ):
        """simplices with fewer than `d + 1` nodes ( segments, triangles in 3D ): a density carried by them, `CodimMesh`"""
        if cls is Mesh and "grads" not in kwargs and nodes is not None and simplices is not None and \
                numpy.ndim( simplices ) == 2 and numpy.ndim( nodes ) == 2 and numpy.shape( simplices )[ 1 ] < numpy.shape( nodes )[ 1 ] + 1:
            from .CodimMesh import CodimMesh
            return CodimMesh( nodes, simplices, *args, **kwargs )
        return super().__new__( cls )

    def __init__( self, nodes, simplices, values = None, target_mass = 1.0, degree = 1, **kwargs ):
        """see the class docstring. The other keyword arguments are for the copies that `normalized_version` makes ( the geometry
        already prepared )"""
        if int( degree ) not in ( 0, 1 ):
            raise ValueError( f"Mesh : `degree` has to be 0 ( a constant per simplex ) or 1 ( affine ) ( got { degree } )" )
        kwargs[ "degree" ] = int( degree )
        if "grads" in kwargs:
            self._bbox = kwargs.pop( "bbox" )
            self._hull_planes = kwargs.pop( "hull_planes", None )
            self.__base_init__( nodes = nodes, simplices = simplices, values = values, target_mass = target_mass, **kwargs )
            return

        nd = numpy.asarray( nodes, dtype = float )
        sx = numpy.asarray( simplices )
        if nd.ndim != 2 or sx.ndim != 2 or sx.shape[ 1 ] != nd.shape[ 1 ] + 1:
            raise ValueError( f"Mesh : `nodes` has to be [ nb_nodes, d ] and `simplices` [ nb_elems, d + 1 ] ( got { nd.shape } and { sx.shape } )" )
        d = nd.shape[ 1 ]
        if d not in ( 2, 3 ):
            raise ValueError( f"Mesh : the dimension of the space has to be 2 or 3 ( got { d } )" )
        if sx.size and ( sx.min() < 0 or sx.max() >= len( nd ) ):
            raise ValueError( "Mesh : `simplices` refers to a node that does not exist" )
        sx = sx.astype( numpy.int64 )
        n_in = len( sx )

        # the geometry ( `_simplices` ): the gradients of the barycentric coordinates, the volumes, the hierarchy, the simplices in the
        # order of its leaves
        keep_perm, sx, G, vol, bvh_lo, bvh_hi, links = _simplices( nd, sx )
        if not len( sx ):
            raise ValueError( "Mesh : no simplex of positive volume" )
        P = nd[ sx ]
        self._bbox = ( P.min( axis = ( 0, 1 ) ), P.max( axis = ( 0, 1 ) ) )

        weights = numpy.repeat( ( vol / ( d + 1 ) )[ :, None ], d + 1, axis = 1 )
        cv = self._corner_values( values, sx, keep_perm, n_in )
        env, self._hull_planes = _envelope_data( nd, sx, _host_or_none( cv ), vol )
        self.__base_init__( nodes = nd, simplices = sx.astype( numpy.int32 ), values = cv, target_mass = target_mass, grads = G,
                            corner_weights = weights, bvh_lo = bvh_lo, bvh_hi = bvh_hi, bvh_links = links.astype( numpy.int32 ),
                            envelope_data = env, **kwargs )

    @staticmethod
    def from_contours( contours, box = None, mesh_size = 0.05, inside = 1.0, outside = 0.0, margin = 0.2 ):
        """a 2D mesh generated by `pygmsh` ( needs it installed ) from closed CONTOURS: `contours` is a list of `[ n, 2 ]` arrays of
        points ( in order, not repeated at the end ), each one the border of a region. The regions are paved with triangles, together
        with a box around them, whose edges follow the contours ( no triangle straddles one ). The density is `inside` ( 1 ) on the
        triangles within a contour and `outside` ( 0 ) on those of the box around.

        `box` is `( lo, hi )`, or `None` for the box of the contours widened by `margin` times its largest side. `mesh_size` is the
        target length of the edges ( a number, handed to `pygmsh` for the points of the contours and the box )."""
        import pygmsh                                            # ( heavy, and optional )
        contours = [ numpy.asarray( c, dtype = float ) for c in contours ]
        if not contours or any( c.ndim != 2 or c.shape[ 1 ] != 2 or len( c ) < 3 for c in contours ):
            raise ValueError( "Mesh.from_contours : `contours` has to be a list of [ n >= 3, 2 ] arrays" )
        if box is None:
            pts = numpy.concatenate( contours )
            lo, hi = pts.min( axis = 0 ), pts.max( axis = 0 )
            pad = margin * float( numpy.max( hi - lo ) )
            box = ( lo - pad, hi + pad )
        ( x0, y0 ), ( x1, y1 ) = numpy.asarray( box, dtype = float )

        with pygmsh.geo.Geometry() as geom:
            inner = [ geom.add_polygon( c, mesh_size = mesh_size ) for c in contours ]
            around = geom.add_polygon( [ [ x0, y0 ], [ x1, y0 ], [ x1, y1 ], [ x0, y1 ] ], mesh_size = mesh_size,
                                       holes = [ p.curve_loop for p in inner ] )
            geom.add_physical( [ p.surface for p in inner ], "inside" )
            geom.add_physical( around.surface, "outside" )
            mesh = geom.generate_mesh()

        block = [ c.type for c in mesh.cells ].index( "triangle" )
        simplices = mesh.cells[ block ].data
        is_inside = numpy.zeros( len( simplices ), bool )
        is_inside[ mesh.cell_sets[ "inside" ][ block ] ] = True
        values = numpy.where( is_inside, inside, outside )
        return Mesh( nodes = mesh.points[ :, :2 ], simplices = simplices, values = numpy.repeat( values[ :, None ], 3, axis = 1 ) )

    @staticmethod
    def _corner_values( values, sx, src, n_in ):
        """the DG1 values `[ E, d + 1 ]` of the stored simplices ( `sx`, the input simplex of each in `src` ) from what was given: `None`
        ( ones ), a value per node ( P1 ), or a value per corner of the input simplices ( DG1 ). An array of the backend stays one: the
        gathers are its own ( autodiff goes through them )"""
        k = sx.shape[ 1 ]
        if values is None:
            return numpy.ones( sx.shape )
        if isinstance( values, ( list, tuple ) ):
            values = numpy.asarray( values, dtype = float )
        shape = tuple( numpy.shape( values ) )
        if len( shape ) == 1:
            return values[ sx ]
        if shape == ( n_in, k ):
            return values[ src ]
        raise ValueError( f"Mesh : `values` has to be [ nb_nodes ] ( P1 ) or [ nb_elems, { k } ] ( DG1 ) ( got { shape } )" )

    # ---- the width continuation ( C++: `sdotplan/convolved/Mesh.h` ) -----------------------------------------------------------

    #: the relative precision of the Chebyshev series of the spreading ( `sdot.corner_averages`, `MeshPath::eps` )
    SPREAD_EPS = 1e-8
    #: the envelope is stored when the support misses more than this fraction of its convex hull ( a hole, a concavity )
    ENVELOPE_GAP = 1e-6

    def _host_geometry( self ):
        """`( nodes, simplices, values )` on the host, or `None` ( a tracer )"""
        try:
            return ( numpy.asarray( self.nodes, dtype = float ), numpy.asarray( self.simplices ),
                     numpy.asarray( self.values, dtype = float ).reshape( -1, int( self.nb_corners.value ) ) )
        except ( TypeError, ValueError, RuntimeError ):
            return None

    def random_points( self, n, seed = None ):
        """`n` points drawn by the density ( a host `[ n, d ]` array ): the simplices by their mass, then in each one by rejection on
        its affine density -- the start of `sdot.quantization`. Drawn in the box of the domain, the seeds that fall where the
        density is zero ( around the mesh, in a hole ) have no mass, and the first solve crawls"""
        rng = numpy.random.default_rng( seed )
        nodes, sx, values = self._host_geometry()
        values = numpy.maximum( values, 0 )
        mass = ( values * numpy.asarray( self.corner_weights, dtype = float ) ).sum( axis = 1 )
        Q = nodes[ sx ]
        res = numpy.zeros( ( 0, nodes.shape[ 1 ] ) )
        while len( res ) < n:
            m = 2 * ( n - len( res ) ) + 16
            e = rng.choice( len( Q ), m, p = mass / mass.sum() )
            b = rng.exponential( size = ( m, Q.shape[ 1 ] ) )             # ( uniform barycentric coordinates )
            b /= b.sum( axis = 1, keepdims = True )
            keep = rng.random( m ) * values[ e ].max( axis = 1 ) <= ( b * values[ e ] ).sum( axis = 1 )
            res = numpy.concatenate( [ res, numpy.einsum( "ni,nic->nc", b[ keep ], Q[ e[ keep ] ] ) ] )
        return res[ :n ]

    def spread( self, k ):
        """= Internals

        the same mesh, the values spread by `k` corner averages ( `A_k`, see the class docstring: what the C++ continuation computes
        at each stage, `MeshPath.h` ); `self` for `k = 0`"""
        if k <= 0:
            return self
        from ..corner_averages import corner_averages
        nodes, sx, cv = self._host_geometry()
        return self.with_values( corner_averages( nodes, sx, cv, [ k ], method = "cheb", eps = self.SPREAD_EPS )[ 0 ] )

    def with_values( self, values, current_mass = None ):
        """the same mesh ( geometry, hierarchy ) with other DG1 values `[ nb_elems, d + 1 ]`, in the order of `self.simplices`"""
        return Mesh(
            self.nodes, self.simplices, values = values, target_mass = self.target_mass,
            grads = self.grads, corner_weights = self.corner_weights, bvh_lo = self.bvh_lo, bvh_hi = self.bvh_hi, bvh_links = self.bvh_links,
            nb_nodes = self.nb_nodes.value, nb_elems = self.nb_elems.value, nb_corners = self.nb_corners.value,
            nb_bnodes = self.nb_bnodes.value, nb_links = self.nb_links.value, nb_dims = self.nb_dims.value, degree = self.degree.value,
            envelope_data = self.envelope_data, nb_env = self.nb_env.value,
            batch_axes = self.batch_axes, bbox = self._bbox, hull_planes = self.__dict__.get( "_hull_planes" ),
            **( {} if current_mass is None else dict( current_mass = current_mass ) ),
        )

    def bounding_half_spaces( self ):
        """the box of the mesh, widened by a margin ( `MARGIN` times its largest side ): the cells must be free to move
        past the border of the mesh, otherwise the border would look fixed to the derivatives while it is not"""
        lo, hi = self._bbox
        pad = self.MARGIN * float( numpy.max( hi - lo ) )
        lo, hi = lo - pad, hi + pad
        d = len( lo )
        return numpy.concatenate( [ numpy.eye( d ), -numpy.eye( d ) ] ), numpy.concatenate( [ hi, -lo ] )

    def periodic_support( self ):
        """the box of the mesh, WITHOUT the margin of `bounding_half_spaces`: what a periodicity repeats ( `periodicity = True` reads
        its periods from it )"""
        lo, hi = self._bbox
        d = len( lo )
        return numpy.concatenate( [ numpy.eye( d ), -numpy.eye( d ) ] ), numpy.concatenate( [ hi, -lo ] )

    def periodized( self, setup ):
        """= Internals

        the mesh and its images by the group of a periodicity, as one mesh ( `Distribution.periodized` ): the simplices whose
        image meets the start box of the cells, copied with their nodes, their gradients turned, and a new hierarchy. The values
        are those of the simplices copied ( an indexing: the derivatives go back to `values` ); the nodes are constants. Its
        envelope is the BOX of the mesh ( what the periodicity repeats ), when the support misses part of it, repeated the same way."""
        nodes, sx = numpy.asarray( self.nodes, dtype = float ), numpy.asarray( self.simplices ).astype( numpy.int64 )
        G, cw = numpy.asarray( self.grads, dtype = float ), numpy.asarray( self.corner_weights, dtype = float )
        n, d = nodes.shape
        P = nodes[ sx ]
        ec, eh = ( P.min( axis = 1 ) + P.max( axis = 1 ) ) / 2, ( P.max( axis = 1 ) - P.min( axis = 1 ) ) / 2
        slo, shi = setup.start_lo, setup.start_hi
        all_nodes, all_sx, all_G, src = [], [], [], []
        for t, a in enumerate( setup.maps_meeting( *self._bbox ) ):
            L, s = a[ :, :d ], a[ :, d ]
            c, h = ec @ L.T + s, eh @ numpy.abs( L ).T
            keep = numpy.nonzero( ( ( c - h < shi ) & ( c + h > slo ) ).all( axis = 1 ) )[ 0 ]
            if not len( keep ):
                continue
            all_nodes.append( nodes @ L.T + s )
            all_sx.append( sx[ keep ] + ( len( all_nodes ) - 1 ) * n )
            all_G.append( G[ keep ] @ L.T )                        # ( `lambda( L x + s ) = lambda_0( x )`: its gradient turns with `L` )
            src.append( keep )
        sx_all, src = numpy.concatenate( all_sx ), numpy.concatenate( src )
        used, sx_all = numpy.unique( sx_all, return_inverse = True )   # ( the nodes of the simplices kept, numbered anew )
        nodes_all = numpy.concatenate( all_nodes )[ used ]
        sx_all = sx_all.reshape( -1, d + 1 )
        G_all = numpy.concatenate( all_G )

        P = nodes_all[ sx_all ]
        perm, bvh_lo, bvh_hi, links = build_bvh( P.min( axis = 1 ), P.max( axis = 1 ) )
        sx_all, G_all, src = sx_all[ perm ], G_all[ perm ], src[ perm ]
        values = getattr( self.values, "raw", self.values )
        lo, hi = self._bbox
        corners = numpy.array( [ [ ( hi if ( c >> a ) & 1 else lo )[ a ] for a in range( d ) ] for c in range( 1 << d ) ], dtype = float )
        env, planes = _envelope_data( nodes, sx, _host_or_none( self.values ), cw[ :, 0 ] * ( d + 1 ), hull_points = corners,
                                      maps = [ a for a in setup.maps_meeting( *self._bbox ) ], start = ( slo, shi ) )
        return Mesh(
            nodes_all, sx_all.astype( numpy.int32 ), values = values[ ..., src, : ], target_mass = self.target_mass, degree = self.degree.value,
            grads = G_all, corner_weights = cw[ src ], bvh_lo = bvh_lo, bvh_hi = bvh_hi, bvh_links = links.astype( numpy.int32 ),
            envelope_data = env, batch_axes = self.batch_axes, bbox = ( P.min( axis = ( 0, 1 ) ), P.max( axis = ( 0, 1 ) ) ),
            hull_planes = planes, current_mass = self.mass,
        )

    def inscribed_box( self ):
        """= Internals

        the largest cube that fits in ONE simplex where the density is positive ( see `Distribution.inscribed_box` ): a LP per
        simplex, the best kept. A cube that straddles several simplices could be larger, and this one is always inside. A support
        that is not convex: the largest cube in its CONVEX ENVELOPE, where every stage of the continuation is positive ( the
        similarity start packs the seeds there, `Solve.h` )"""
        from ._inscribed import largest_cube
        hull = self.__dict__.get( "_hull_planes" )
        if hull is not None:
            cube = largest_cube( *hull )
            return None if cube is None else cube[ :2 ]
        try:
            nodes, sx = numpy.asarray( self.nodes, dtype = float ), numpy.asarray( self.simplices )
            vals = numpy.asarray( self.values, dtype = float ).reshape( sx.shape )
        except ( TypeError, ValueError, RuntimeError ):      # not readable on the host ( a tracer )
            return None
        best = None
        # the 16 simplices of largest volume among those with a density ( a LP each: not all of a big mesh )
        P_all = nodes[ sx ]
        vol = numpy.abs( numpy.linalg.det( P_all[ :, 1:, : ] - P_all[ :, :1, : ] ) ) * ( vals.max( axis = 1 ) > 0 )
        for e in numpy.argsort( -vol )[ :16 ]:
            if vol[ e ] <= 0:
                break
            P = nodes[ sx[ e ] ]
            # the facet opposite to the corner i: `n . x <= n . p_j` for the other corners p_j, `n` outward
            dirs, offs = [], []
            for i in range( len( P ) ):
                F = numpy.delete( P, i, axis = 0 )
                u, _, vt = numpy.linalg.svd( F[ 1: ] - F[ 0 ] )
                n = vt[ -1 ]
                if n @ ( P[ i ] - F[ 0 ] ) > 0:
                    n = -n
                dirs.append( n ); offs.append( n @ F[ 0 ] )
            cube = largest_cube( numpy.array( dirs ), numpy.array( offs ) )
            if cube is not None and ( best is None or cube[ 2 ] > best[ 2 ] ):
                best = cube
        return None if best is None else best[ :2 ]

    def domain_box( self ):
        """= Internals

        `( lo, hi )` of the domain: the box of the mesh, widened by `MARGIN` ( see `bounding_half_spaces` )"""
        lo, hi = self._bbox
        pad = self.MARGIN * float( numpy.max( hi - lo ) )
        return lo - pad, hi + pad

    # ---- the display of the cells where the mesh has mass ( `PowerDiagram.support_pieces` ) ----------------------------------

    def display_blocks( self, threshold = 0.0 ):
        """= Internals

        `( dirs, offs, ids )`: one block per simplex with mass -- a corner `> threshold * max( values )` -- ( see
        `Distribution.display_blocks` ). Its `d + 1` facets are `SEAM`s when they are shared with another simplex and the density
        exceeds the threshold somewhere on them ( the neighbour then holds the same part of the facet ), `SUPPORT`s otherwise; a
        positive threshold adds the plane `rho = threshold` where the simplex has nodes under it ( a `SUPPORT`: the density is
        affine on a simplex, so `rho > threshold` is a half-space there )."""
        return self._display( threshold )[ "blocks" ]

    def blocks_of_cells( self, cells, threshold = 0.0 ):
        """= Internals

        `( owners, blocks )` for the cells of `cells` ( see `Distribution.blocks_of_cells` ). The border of the support is
        made of the `SUPPORT` facets ( and of the `rho = threshold` planes ): a cell whose box meets the box of none of them
        does not cross it, and is kept whole ( block `-1` ) if its centroid is in a block, dropped otherwise. The others are cut
        to each block their box meets ( `overlapping_pairs` )."""
        from ._display import cell_vertices, boxes_of, overlapping_pairs
        g = self._display( threshold )
        dirs, offs, _ = g[ "blocks" ]

        vp, live, nv = cell_vertices( cells )
        clo, chi = boxes_of( vp, live )
        n = len( nv )
        i, j = overlapping_pairs( clo, chi, g[ "box_lo" ], g[ "box_hi" ] )
        alive = nv[ i ] > 0
        i, j = i[ alive ], j[ alive ]

        on_rim = numpy.zeros( n, bool )
        on_rim[ overlapping_pairs( clo, chi, g[ "rim_lo" ], g[ "rim_hi" ] )[ 0 ] ] = True

        # the cells off the rim: in the support or out of it, as their centroid ( in a block: under all its walls )
        centroid = numpy.where( live[ ..., None ], vp, 0 ).sum( axis = 1 ) / numpy.maximum( nv, 1 )[ :, None ]
        off = ~on_rim[ i ]
        ci, cj = i[ off ], j[ off ]
        s = numpy.einsum( "pfc,pc->pf", dirs[ cj ], centroid[ ci ] ) - offs[ cj ]
        inside = numpy.zeros( n, bool )
        inside[ ci[ ( s <= 1e-12 * ( 1 + numpy.abs( offs[ cj ] ) ) ).all( axis = 1 ) ] ] = True
        whole = numpy.nonzero( ( nv > 0 ) & ~on_rim & inside )[ 0 ]

        cut = on_rim[ i ]
        return numpy.concatenate( [ whole, i[ cut ] ] ), numpy.concatenate( [ numpy.full( len( whole ), -1 ), j[ cut ] ] )

    #: beyond this number of simplices with mass, the display does not merge them into larger blocks ( a loop on the host )
    DISPLAY_MERGE_LIMIT = 200_000

    def _display( self, threshold ):
        """the blocks where the mesh has mass, their boxes, and the boxes of the border of the support -- once per `threshold`"""
        cache = self.__dict__.setdefault( "_display_cache", {} )
        key = float( threshold )
        if key in cache:
            return cache[ key ]
        from ..Cell import SEAM, SUPPORT
        from ._display import pack_blocks

        nodes = numpy.asarray( self.nodes, dtype = float )
        sx = numpy.asarray( self.simplices ).astype( numpy.int64 )
        G = numpy.asarray( self.grads, dtype = float )
        E, d = len( sx ), nodes.shape[ 1 ]
        v = numpy.asarray( self.values, dtype = float ).reshape( E, d + 1 )  # ( DG1 )
        thr = key * float( v.max( initial = 0 ) )
        kept = v.max( axis = 1 ) > thr

        # the facet opposite to corner `i`: shared ( two simplices hold the same nodes ) and with mass on it -> a seam
        opp = numpy.stack( [ numpy.sort( numpy.delete( sx, i, axis = 1 ), axis = 1 ) for i in range( d + 1 ) ], axis = 1 )
        _, inv, cnt = numpy.unique( opp.reshape( -1, d ), axis = 0, return_inverse = True, return_counts = True )
        inv = inv.reshape( E, d + 1 )
        shared = cnt[ inv ] >= 2
        fmax = numpy.stack( [ numpy.delete( v, i, axis = 1 ).max( axis = 1 ) for i in range( d + 1 ) ], axis = 1 )
        # ( the density is DG1: the neighbour has its own values on the facet, a jump to zero there is a border of the support )
        both = numpy.full( len( cnt ), numpy.inf )
        numpy.minimum.at( both, inv.reshape( -1 ), fmax.reshape( -1 ) )
        ids = numpy.where( shared & ( both[ inv ] > thr ), SEAM, SUPPORT ).astype( numpy.int32 )

        # the facets as half-spaces: `lambda_i >= 0`, `lambda_i( x ) = G_i . ( x - x_0 ) + delta_i0` ( see `Mesh.h` )
        P = nodes[ sx ]
        gn = numpy.linalg.norm( G, axis = 2 )
        dirs = - G / gn[ ..., None ]
        offs = ( numpy.eye( d + 1 )[ 0 ][ None, : ] - numpy.einsum( "ekc,ec->ek", G, P[ :, 0 ] ) ) / gn

        # `rho >= thr`: `rho( x ) = g . ( x - x_0 ) + v_0`, `g = sum_i v_i G_i` -- where a node is under the threshold
        gr = numpy.einsum( "ek,ekc->ec", v, G )
        ng = numpy.linalg.norm( gr, axis = 1 )
        plane = ( v.min( axis = 1 ) <= thr ) & ( ng > 0 ) & ( thr > 0 )
        safe = numpy.where( ng > 0, ng, 1 )
        rdir = - gr / safe[ :, None ]
        roff = ( v[ :, 0 ] - thr - numpy.einsum( "ec,ec->e", gr, P[ :, 0 ] ) ) / safe

        # the blocks: each simplex with mass, then merged with its neighbours while the union stays convex ( `_merge_blocks` )
        keep = numpy.nonzero( kept )[ 0 ]
        blocks = [ dict( nodes = set( sx[ e ].tolist() ),
                         walls = { int( inv[ e, i ] ): ( dirs[ e, i ], offs[ e, i ], int( ids[ e, i ] ) ) for i in range( d + 1 ) },
                         rho = ( rdir[ e ], roff[ e ] ) if plane[ e ] else None ) for e in keep ]
        if len( blocks ) <= self.DISPLAY_MERGE_LIMIT:
            blocks = _merge_blocks( blocks, nodes, SEAM )

        wd, wo, wi = [], [], []
        for blk in blocks:
            walls = list( blk[ "walls" ].values() )
            if blk[ "rho" ] is not None:
                walls.append( ( blk[ "rho" ][ 0 ], blk[ "rho" ][ 1 ], SUPPORT ) )
            wd.append( numpy.array( [ w[ 0 ] for w in walls ] ) )
            wo.append( numpy.array( [ w[ 1 ] for w in walls ] ) )
            wi.append( numpy.array( [ w[ 2 ] for w in walls ] ) )
        pts = [ nodes[ sorted( blk[ "nodes" ] ) ] for blk in blocks ]

        # the border of the support: the `SUPPORT` facets of the simplices with mass, and those that carry a `rho` plane
        e, i = numpy.nonzero( ( ids == SUPPORT ) & kept[ :, None ] )
        F = nodes[ opp[ e, i ] ]                                            # [ nb, d, d ]
        R = P[ plane & kept ]
        rim_lo = numpy.concatenate( [ F.min( axis = 1 ), R.min( axis = 1 ) ] ).reshape( -1, d )
        rim_hi = numpy.concatenate( [ F.max( axis = 1 ), R.max( axis = 1 ) ] ).reshape( -1, d )

        res = cache[ key ] = dict( rim_lo = rim_lo, rim_hi = rim_hi, blocks = pack_blocks( wd, wo, wi ),
                                   box_lo = numpy.array( [ p.min( axis = 0 ) for p in pts ] ).reshape( -1, d ),
                                   box_hi = numpy.array( [ p.max( axis = 0 ) for p in pts ] ).reshape( -1, d ) )
        return res

    def normalized_version( self, nb_dims = None ):
        mass = self.mass
        if not self.target_mass.is_defined:
            return self
        return self.with_values( self.target_mass / mass * self.values, current_mass = self.target_mass )

    def _update_current_mass( self ):
        self.current_mass = ( self.values * self.corner_weights ).sum( axis = self.num_corner ).sum( axis = self.num_elem )


def _host_or_none( values ):
    """`values` as a host array, or `None` ( a tracer )"""
    try:
        return numpy.asarray( getattr( values, "raw", values ), dtype = float )
    except Exception:                                      # ( a tracer of any framework )
        return None


def _simplices( nd, sx ):
    """the geometry of the simplices `sx` of the nodes `nd`: `( kept, sx, G, vol, bvh_lo, bvh_hi, links )` -- the flat ones dropped
    ( `kept` the input number of each one kept ), the gradients of the barycentric coordinates ( `[ E, d + 1, d ]` ), the volumes, and a
    hierarchy ( `build_bvh` ) whose leaves are ranges of the simplices, returned in that order"""
    d = nd.shape[ 1 ]
    P = nd[ sx ]                                                           # [ E, d + 1, d ]
    A = P[ :, 1:, : ] - P[ :, :1, : ]
    det = numpy.linalg.det( A )
    keep = numpy.abs( det ) > 0                                            # ( a flat simplex has no volume to give )
    sx, P, A, det = sx[ keep ], P[ keep ], A[ keep ], det[ keep ]
    kept = numpy.nonzero( keep )[ 0 ]
    if not len( sx ):
        return kept, sx, numpy.zeros( ( 0, d + 1, d ) ), numpy.zeros( 0 ), numpy.zeros( ( 0, d ) ), numpy.zeros( ( 0, d ) ), numpy.zeros( ( 0, 4 ), int )
    factorial = float( numpy.prod( numpy.arange( 1, d + 1 ) ) )
    vol = numpy.abs( det ) / factorial
    G = numpy.empty( ( len( sx ), d + 1, d ) )
    G[ :, 1:, : ] = numpy.swapaxes( numpy.linalg.inv( A ), 1, 2 )
    G[ :, 0, : ] = - G[ :, 1:, : ].sum( axis = 1 )
    perm, bvh_lo, bvh_hi, links = build_bvh( P.min( axis = 1 ), P.max( axis = 1 ) )
    return kept[ perm ], sx[ perm ], G[ perm ], vol[ perm ], bvh_lo, bvh_hi, links


def _envelope_data( nodes, sx, cv, vol, hull_points = None, maps = None, start = None ):
    """THE CONVEX ENVELOPE of a mesh, packed for the C++ ( `sdotplan/convolved/MeshPath.h`, `MeshEnvelope` ):

        [ fill, Nh, H, Bh, nodes [ Nh, d ], simplices [ H, d + 1 ], grads [ H, d + 1, d ], bvh_lo [ Bh, d ], bvh_hi [ Bh, d ], bvh_links [ Bh, 4 ] ]

    and its half-spaces `( dirs, offs )` ( `inscribed_box` ), or `[ 1, 0, 0, 0 ]` and `None` when the support is convex ( up to
    `Mesh.ENVELOPE_GAP` ) or not readable ( `cv` is `None`: a tracer, every simplex counted ). The envelope is the convex hull of the
    simplices with mass ( `hull_points` instead: of these points -- the box of the mesh under a periodicity ), covered by a Delaunay of
    its vertices; `fill` the volume of the mesh ( `vol`, per simplex ) over the hull's. With `maps` ( `[ d, d + 1 ]` affine maps of a
    periodicity ) and `start` ( `( lo, hi )` ), its images meeting the start box, as `Mesh.periodized` repeats the simplices."""
    from scipy.spatial import ConvexHull, Delaunay
    d = nodes.shape[ 1 ]
    none = ( numpy.array( [ 1.0, 0, 0, 0 ] ), None )
    pos = numpy.ones( len( sx ), bool ) if cv is None or cv.shape != sx.shape else cv.max( axis = 1 ) > 0
    if not pos.any():
        return none
    pts = hull_points if hull_points is not None else nodes[ numpy.unique( sx[ pos ] ) ]
    try:
        hull = ConvexHull( pts )
    except Exception:                                      # ( a flat support: no hull of positive volume )
        return none
    if hull.volume <= float( vol[ pos ].sum() ) * ( 1 + Mesh.ENVELOPE_GAP ):
        return none
    hp = pts[ hull.vertices ]
    hs = Delaunay( hp ).simplices
    planes = ( hull.equations[ :, :d ], -hull.equations[ :, d ] )
    if maps is not None:                                   # ( the images of the envelope that meet the start box )
        slo, shi = start
        P = hp[ hs ]
        ec, eh = ( P.min( axis = 1 ) + P.max( axis = 1 ) ) / 2, ( P.max( axis = 1 ) - P.min( axis = 1 ) ) / 2
        all_nodes, all_sx = [], []
        for a in maps:
            L, sh = a[ :, :d ], a[ :, d ]
            c, h = ec @ L.T + sh, eh @ numpy.abs( L ).T
            keep = numpy.nonzero( ( ( c - h < shi ) & ( c + h > slo ) ).all( axis = 1 ) )[ 0 ]
            if len( keep ):
                all_sx.append( hs[ keep ] + len( all_nodes ) * len( hp ) )
                all_nodes.append( hp @ L.T + sh )
        if not all_sx:
            return none
        fill = float( vol.sum() ) / float( hull.volume )
        hp, hs = numpy.concatenate( all_nodes ), numpy.concatenate( all_sx )
    else:
        fill = float( vol.sum() ) / float( hull.volume )
    _, hs, G, _, blo, bhi, links = _simplices( hp, hs )
    if not len( hs ):
        return none
    data = numpy.concatenate( [ [ fill, len( hp ), len( hs ), len( blo ) ], hp.ravel(), hs.ravel(), G.ravel(), blo.ravel(), bhi.ravel(), links.ravel() ] )
    return data.astype( float ), planes


def _merge_blocks( blocks, nodes, seam ):
    """Simplices with mass merged into larger CONVEX blocks, for the display ( `Mesh.display_blocks` ). A block is
    `dict( nodes, walls, rho )`: its nodes, its walls by facet number `{ facet: ( dir, off, id ) }` and the plane `rho = threshold`
    when it has one. Two blocks are merged, greedily, round after round, when they share a `SEAM` facet and

      * all their shared facets lie on ONE plane -- then the union is the intersection of their other walls as soon as
      * each one's nodes are under the other's other walls ( the union is convex ),
      * and two other walls on the same plane carry the same identifier ( a wall stays a seam or a border over all its extent ).

    A block with a `rho` plane is not merged: its region is not the hull of its nodes."""
    def coplanar( a, b, tol = 1e-9 ):
        return abs( abs( float( a[ 0 ] @ b[ 0 ] ) ) - 1 ) < tol and \
               abs( float( a[ 1 ] ) - float( b[ 1 ] ) * float( numpy.sign( a[ 0 ] @ b[ 0 ] ) ) ) < tol * ( 1 + abs( float( a[ 1 ] ) ) )

    def under( pts, walls ):
        return all( ( pts @ w[ 0 ] - w[ 1 ] <= 1e-9 * ( 1 + abs( w[ 1 ] ) ) ).all() for w in walls )

    def merged( A, B ):
        if A[ "rho" ] is not None or B[ "rho" ] is not None:
            return None
        common = A[ "walls" ].keys() & B[ "walls" ].keys()
        cw = [ A[ "walls" ][ f ] for f in common ]
        if not cw or any( w[ 2 ] != seam for w in cw ) or not all( coplanar( cw[ 0 ], w ) for w in cw[ 1: ] ):
            return None
        ea = [ w for f, w in A[ "walls" ].items() if f not in common ]
        eb = [ w for f, w in B[ "walls" ].items() if f not in common ]
        if not under( nodes[ list( B[ "nodes" ] ) ], ea ) or not under( nodes[ list( A[ "nodes" ] ) ], eb ):
            return None
        if any( wa[ 2 ] != wb[ 2 ] and coplanar( wa, wb ) for wa in ea for wb in eb ):
            return None
        walls = { f: w for f, w in A[ "walls" ].items() if f not in common }
        walls.update( { f: w for f, w in B[ "walls" ].items() if f not in common } )
        return dict( nodes = A[ "nodes" ] | B[ "nodes" ], walls = walls, rho = None )

    alive = list( blocks )
    while True:
        owner = {}                                          # facet -> the blocks that hold it
        for b, blk in enumerate( alive ):
            for f, w in blk[ "walls" ].items():
                if w[ 2 ] == seam:
                    owner.setdefault( f, [] ).append( b )
        used, out, changed = set(), {}, False
        for f, bs in owner.items():
            if len( bs ) != 2 or bs[ 0 ] in used or bs[ 1 ] in used:
                continue
            m = merged( alive[ bs[ 0 ] ], alive[ bs[ 1 ] ] )
            if m is None:
                continue
            used.update( bs )
            out[ bs[ 0 ] ] = m
            changed = True
        if not changed:
            return alive
        alive = [ out.get( b, blk ) for b, blk in enumerate( alive ) if b not in used or b in out ]


# ( the signature of `Mesh( ... )` is that of `__init__`, not that of the `__new__` that sends lower dimensions to `CodimMesh` )
import inspect as _inspect
Mesh.__signature__ = _inspect.signature( Mesh.__init__ ).replace( parameters = list( _inspect.signature( Mesh.__init__ ).parameters.values() )[ 1: ] )
