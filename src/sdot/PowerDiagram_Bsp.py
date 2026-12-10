"""The seeds in BSP TREE ORDER: `sorted_positions` / `sorted_weights` are the seeds
permuted the way `tree.seed_indices` arranges them, so that a leaf reads in one piece, and
each cell is cut only by the seeds the tree could not rule out ( `AaBsp.py`,
`cell/Providers.h::ProviderBsp` ).

Everything the kernel handles is in that order -- ranks, cut identifiers,
gradients on the seeds -- and this is where we translate: `positions` / `weights` give the seeds back
in the user's order, measures and cells leave the kernel already at their index
( `user_id( k )` ), and the gathering `sorted = positions[ seed_indices ]` is an operation of the
backend, DIFFERENTIABLE: a derivative with respect to `sorted_positions` comes back to `positions` on its own.

On a CUDA card, in 2D and 3D, the tree is built by the card ( `AaBsp._init_on_card` ): the order and its inverse are then
the card's arrays ( tracers under a `jit`, positions traced or not ), and the gathers run there.

Changing the WEIGHTS does not change the tree, only the affine majorant each node carries
( `refresh_weight_majorants` ): this is what makes a diagram reusable from one step to the next
of a fit ( `SdotPlanNd` ). Changing the POSITIONS rebuilds it.

THE MEMORY ( `memo_nbrs [ n, K ]`, `memo_counts [ n ]`, in tree ranks ): the neighbors of
each cell at the last `measures`, which the provider proposes first to the next one
( `cell/Providers.h`, `MEMO` ). Written by the `measures` kernel into two fresh tensors,
taken back here after the call ( the inputs and outputs of a call are disjoint ) -- except under a
trace, where what comes out is a tracer: the previous memory stays, it is always valid. Erased
with the tree, when the positions change, and unbound until the first `measures`. `memory = 0` does not name it: `NoneTensor` on the C++ side, and the
ordinary path at compile time.
"""

import math
import os

import numpy as np

import loom
import loom
from loom.compilation.FfiCode import FfiCode
from loom.tensor import Axis, IntTensor, RealTensor, ShapeVar
from loom.util import Aggregate

from .AaBsp import AaBsp, take_rows
from .CellScratch import fp_size
from .PowerDiagram import PowerDiagram


class PowerDiagram_Bsp( PowerDiagram ):
    tree             : AaBsp

    sorted_positions : RealTensor[ "num_point", "dim" ]
    sorted_weights   : RealTensor[ "num_point" ]

    memo_nbrs        : IntTensor[ "num_point", "num_memo", dict( size = 32 ) ]
    memo_counts      : IntTensor[ "num_point", dict( size = 32 ) ]
    num_memo         : Axis[ "nb_memo" ]
    nb_memo          : ShapeVar

    def _default_memory( self, d ):
        """no neighbour memory by default where the card's 3D cells take the calls: they neither read nor write it"""
        if d == 3 and card_cells_enabled( self.use_card_cells ):
            return 0
        return super()._default_memory( d )

    def _init_seeds( self, positions, weights, accelerator ):
        tree = accelerator if isinstance( accelerator, AaBsp ) else AaBsp( positions, weights )
        n = int( tree.nb_bsp_seeds.value )
        if n != int( positions.shape[ 0 ] ):
            raise ValueError( f"the accelerator was built on { n } seeds, this diagram has { int( positions.shape[ 0 ] ) }" )
        # the order and its inverse: host arrays for a tree built on the host, the card's ( maybe traced ) for a tree built
        # there ( `AaBsp._init_on_card` ) -- the gathers below then run on the card too
        self._rank_of = tree.rank_of_seeds()
        if isinstance( self._rank_of, np.ndarray ):
            self._order = np.asarray( tree.seed_indices ).reshape( -1 ).astype( np.int64 )
        else:
            self._order = getattr( tree.seed_indices, "raw", tree.seed_indices ).reshape( -1 )
        # ( the positions in the tree's order: those its construction wrote, when it was built on this very array -- else gathered )
        sorted_pos = tree.take_sorted_positions( positions )
        res = { "tree": tree, "sorted_positions": self._gather( positions ) if sorted_pos is None else sorted_pos }
        if weights is not None:
            res[ "sorted_weights" ] = self._gather( weights )
            # a tree coming from outside may have been built on other weights, or none: its majorant
            # is redone on THESE ( built here, it already has them; so has a tree built on these very weights )
            if tree is accelerator and getattr( tree, "_majorant_weights", None ) is not weights:
                tree.refresh_weight_majorants( res[ "sorted_positions" ], res[ "sorted_weights" ] )
        # the memory starts unbound: the first `measures` takes the ordinary path ( nothing to read ) and writes it.
        # No zeroed `[ n, K ]` input for that call: its copy alone cost the first call ~40 ms at 1e6 seeds in 3D
        res[ "nb_memo" ] = int( getattr( self, "_memory", 0 ) )
        res[ "memo_nbrs" ] = None
        res[ "memo_counts" ] = None
        self._ring_graph = None                          # ( the graph of the last sweep: `_measures_by_sweep` )
        self._measured_once = False                      # ( the first `measures` goes to the per-cell kernel: see there )
        self._maj_adopted = None                         # ( the majorants this diagram adopted from its last sweep, `_maj_acc` their loosening )
        self._maj_acc = None
        self._majorants_stale = False                    # ( the tree's majorants are those of these weights: see above )
        return res

    def _memo_for_call( self ):
        if not self._has_memory():
            return "0, 0", {}, None
        nbrs = IntTensor[ self.num_point, self.num_memo, dict( size = 32 ) ]()
        counts = IntTensor[ self.num_point, dict( size = 32 ) ]()
        # the role is carried by the value, so there is no list of paths to merge into
        # those of the call any more: they are arguments like the others, marked.
        return "outputs.memo_nbrs_out, outputs.memo_counts_out", dict(
            memo_nbrs_out = loom.out( nbrs ), memo_counts_out = loom.out( counts ) ), ( nbrs, counts )

    def _has_memory( self ):
        """whether this diagram keeps a neighbour memory ( `memory > 0` ), written or not yet"""
        return int( getattr( self, "_memory", 0 ) ) > 0

    def _memo_after_call( self, produced ):
        if produced is None:
            return
        nbrs, counts = produced
        if loom.is_traced( counts.raw ):          # under a trace: keep the previous memories
            return
        self.memo_nbrs = nbrs.raw
        self.memo_counts = counts.raw

    # ---- the cells of the card ( 2D: `src/sdot/include/sdot/gpu/Cell2D.cuh`, `Laplacian2D.cuh`; 3D: `Cell3D.cuh` ) ----------
    #
    # `measures` on a CUDA device, in 2D: one thread per cell, the cell in registers, the overflow redone by later
    # passes ( a warp per cell in shared, then in global memory ), the tree as aligned records in the kernel's float,
    # the float accuracy fixes of the old GPU campaign. In 3D: a warp per cell, its vertices on the lanes' registers
    # ( 64, then 128 ), the overflow in a global-memory pass; the same outputs, the same fixes, the same scheme below. It takes the call only where it computes the SAME thing: a
    # constant density ( none, or an `Image` whose values are all equal on exactly the box ), a box domain, no
    # neighbour memory -- and it is an ffi call like the others, with its own ADJOINT ( `measures_vjp`: the facets of
    # each cell, gathered ), so a traced or differentiated call takes it too. `use_card_cells = False` on a diagram,
    # or `SDOT_CARD_CELLS=0`, sends every call to the generic path ( the tests compare the two ).
    #
    # NOTHING IS READ BACK, NOTHING RUNS AGAIN: the fourth pass ( global memory ) works within a FIXED budget taken once
    # per call, `card_overflow_warps_for` slots of `card_max_vertices` vertices ( the per-cell limit ), the cells that
    # reach it going through the slots in successive batches ( `Cell2D.cuh::Overflow` ); the forward, the backward and
    # the card's Newton use the same scheme. Past `card_max_vertices` a cell is a `KernelFailure` naming its seed ( eager
    # and traced ), never a NaN.

    use_card_cells = True
    #: the hard limit of vertices per cell ( the size of a slot of the fourth pass )
    card_max_vertices = 1 << 15
    #: how many cells the fourth pass holds at once ( its slots; fewer when the slots would exceed `card_overflow_bytes` )
    card_overflow_warps = 64
    #: the most memory the fourth pass's slots take from the call's pool
    card_overflow_bytes = 256 << 20

    def _card_overflow_warps( self, variant ):
        """the slots of the fourth pass for this diagram and variant ( `card_overflow_warps_for` )"""
        return card_overflow_warps_for( variant, int( self.nb_points.value ), int( self.card_max_vertices ),
                                        int( self.card_overflow_warps ), int( self.card_overflow_bytes ) )

    def _card_failures( self ):
        """what the kernel's failure codes mean ( `Cell2D.cuh::Failure`, `Cell3D.cuh::Failure` )"""
        return { 1: ( "a cell of the power diagram has more than " + str( self.card_max_vertices ) + " vertices ( seed {value} ): "
                      "raise `card_max_vertices` on the diagram, or look at the input ( coincident seeds? )" ),
                 2: ( "the cell of seed {value} could not be cut consistently in the kernel's float ( a degenerate input: "
                      "coincident or cospherical seeds at the rounding? ); the double kernel ( kernel_dtype = 'FP64' ) may take it" ) }

    def _card_density( self, traced_ok = False ):
        """the constant density the card integrates, or `None` when the distribution is not a constant on the box. `traced_ok`:
        a constant that is only known in the program ( a traced one: a polytope's density, an image of ONE pixel -- the target
        of a solve is normalized by the source's mass, traced under a `jit` ) is returned as it is, for a call that reads it on
        the card ( the solve: `set_density` ); the measures' kernel is not differentiated with respect to it, so it does not"""
        if self.distribution is None:
            return 1.0
        from .distributions.Image import Image
        from .distributions.Polytope import Polytope
        dist = self.distribution
        if isinstance( dist, Polytope ):
            # a constant on the polytope, which the domain of this diagram already is ( its support is added to the boundaries ):
            # the cells are inside it, and the card integrates a constant
            try:
                return float( np.asarray( dist.density ).reshape( -1 )[ 0 ] )
            except ( TypeError, ValueError, RuntimeError ):     # a traced density: the generic path
                return getattr( dist.density, "raw", dist.density ).reshape( -1 )[ 0 ] if traced_ok else None
        if not isinstance( dist, Image ) or dist.is_polynomial:
            return None
        try:
            nb_pixels = int( np.prod( np.asarray( dist.shape.value ) ) )
            if nb_pixels > 64:                           # reading the values is only cheap when they are few
                return None
            try:
                vals = np.asarray( dist.values, dtype = float ).reshape( -1 )
            except Exception:
                if not ( traced_ok and nb_pixels == 1 ):
                    raise
                vals = None                              # ( one pixel, traced: a constant whatever its value )
            geo = dist._grid_geometry()
            mi = np.asarray( self.box_min, dtype = float ).reshape( -1 )
            ma = np.asarray( self.box_max, dtype = float ).reshape( -1 )
        except Exception:                                  # a traced or differentiated image: the generic path
            return None
        if geo is None or ( vals is not None and ( vals.size == 0 or not np.all( vals == vals[ 0 ] ) ) ):
            return None
        rho = float( vals[ 0 ] ) if vals is not None else dist.values.raw.reshape( -1 )[ 0 ]
        if self._periodic is not None:
            # repeated by the group, a constant image is the same constant wherever the cells go ( the start box is wider than it )
            return rho
        d, frame, origin, lo, hi = geo
        if not np.array_equal( frame, np.eye( d ) ):
            return None
        scale = max( float( np.abs( np.concatenate( [ mi, ma ] ) ).max() ), 1.0 )
        if np.abs( origin + lo - mi ).max() > 1e-12 * scale or np.abs( origin + hi - ma ).max() > 1e-12 * scale:
            return None
        return rho

    def _card_takes( self, solver = False ):
        """whether the card's cells take this diagram, its density apart: 2D or 3D, a box domain, the BSP tree, no neighbour
        memory, a CUDA device ( and neither `use_card_cells = False` nor `SDOT_CARD_CELLS=0` ). GROUPS: in the card's SOLVE
        and its `laplacian_solve` only ( `solver`: `gpu/CardGroups.cuh`, `Newton2D.cuh` ) -- the diagram's other calls take the
        generic path ( their adjoint is not written for the card's cells )"""
        if not card_cells_enabled( self.use_card_cells ):
            return False
        if self.dim_count not in ( 2, 3 ) or self._has_memory():
            return False
        if self.group_rep.is_defined and not solver:
            return False
        # a sink ( partial transport ): the cells integrated in balls are written for the card's SOLVE only ( 2D, `Cell2D.cuh::finish_in_ball` );
        # the diagram's own calls take the generic path
        if self.sink_weight.is_defined and ( not solver or self.dim_count != 2 ):
            return False
        # a radial integrand ( `radial_func` ): the card's SOLVE in 2D ( `Cell2D.cuh::finish_radial` ); the diagram's own calls take the generic path
        if self.radial_eps.is_defined and ( not solver or self.dim_count != 2 ):
            return False
        # a periodicity: the card's cells walk the translations of the images ( `Cell2D.cuh`, `Cell3D.cuh`: `Problem::img` );
        # rotations and symmetries take the generic path ( `diagram/Common.h` )
        if self._periodic is not None and self._periodic.linear is not None:
            return False
        if not getattr( loom.resolved_device(), "is_cuda_gpu", False ):
            return False
        # a box, and other half-spaces ( a convex polygon or polyhedron: `Cuts` of `gpu/Cell2D.cuh`, `gpu/Cell3D.cuh` )
        return self.box_min.is_defined

    def _card_variant( self ):
        """`( C++ variant, density )` of the dedicated kernel for this diagram, or `None` ( the generic path ) --
        see `card_variant_for` for what is chosen from the inputs"""
        if not self._card_takes():
            return None
        rho = self._card_density()
        if rho is None:
            return None
        from .CellScratch import fp_size
        # ( the identifiers of the cuts go up to `n` times the number of images )
        nb_ids = int( self.nb_points.value ) * ( 1 if self._periodic is None else len( self._periodic.shifts ) )
        variant = card_variant_for( fp_size( self._domain_cell().kernel_dtype ), nb_ids,
                                    int( self.tree.nb_bsp_nodes.value ), self.dim_count,
                                    **( { "kids": True } if getattr( self.tree, "kids", False ) else {} ) )
        return variant, rho

    def _card_solve_density( self ):
        """WHAT THE CARD'S SOLVE INTEGRATES ( `gpu/Density2D.cuh` ), or `None` when it can not:

          * `kind = "const"`: `rho`, and for the width continuation whether the CPU would convolve the distribution
            ( `conv_possible`: an `Image` of equal values does, to itself; no distribution does not ) and its `min_scale`;
          * `kind = "image"`: an `Image` with a DIAGONAL frame and UNIFORM knots ( a regular grid ), the domain inside it:
            `values` flattened `j * nx + i` ( `i` along x ), `geom = ( x0, y0, hx, hy, nx, ny )`, `min_scale`
            ( `Convolved< Image >::min_scale` );
          * `kind = "image1"`: an `Image( degree = P )`, `P` 1 to 3, with a DIAGONAL frame, any knots, the domain inside it
            ( `Density2D.cuh::DensImage1` ): `knots` from its corner ( `nx + 1` then `ny + 1` ), `coeffs` its Bernstein coefficients
            `[ nx, ny, ( P + 1 )^2 ]` flattened, `geom = ( x0, y0, P, 0, nx, ny )` -- read on the host, no continuation;
          * `kind = "gauss"`: isotropic `SumOfGaussians`, 2D or 3D: `pos`, `sigma`, `mass` ( the backend's arrays, traced or not );
          * `kind = "image3"` / `"image3p1"` / `"image3p2"` / `"image3p3"`: a 3D `Image` of degree 0 to 3 with a DIAGONAL frame, any knots, the domain inside it
            ( `gpu/DensImage3D.cuh`, `_card_image3` ): `values` its values `[ nx, ny, nz ]` or coefficients `[ nx, ny, nz, ( P + 1 )^3 ]` as the
            backend holds them ( read in place on the card ), `knots` in global coordinates, `shape`, `min_scale`.

        The geometry of an image is read on the host ( it is a constant of the problem ); its values are not."""
        rho = self._card_density( traced_ok = True )
        dist = self.distribution
        from .distributions.Image import Image
        from .distributions.Mesh import Mesh
        from .distributions.SumOfGaussians import SumOfGaussians
        if isinstance( dist, Mesh ):
            # a triangle mesh in 2D, a tetrahedral one in 3D: the card clips the cells' triangles ( `Density2D.cuh::DensMesh` ) or the
            # tetrahedra of their fans ( `Density3D.cuh::DensMesh3` ) against its elements; its continuation is the CPU's ( the path
            # toward its convex envelope, `sdotplan/convolved/MeshPath.h`, on the host's copies ). The tensors are the backend's,
            # traced or not
            d = self.dim_count
            if d not in ( 2, 3 ) or int( dist.simplices.shape[ 1 ] ) != d + 1 or dist.batch_axes:
                return None
            E = int( dist.simplices.shape[ 0 ] )
            values = dist.values.raw
            if int( dist.degree.value ) == 0:
                # degree 0: a constant per element, the mean of its corner values ( `Mesh.h::MeshElementConstDensity` ). The card's
                # element is affine: given the mean at every corner, it is that constant. ( The backend's own ops: positional axis and
                # list indexing hold for numpy, jax and torch, and autodiff goes through them )
                values = ( values.sum( 1 ) / ( d + 1 ) )[ :, None ][ :, [ 0 ] * ( d + 1 ) ]
            return dict( kind = "mesh", conv_possible = True, min_scale = 0.0, nodes = dist.nodes.raw, values = values,
                         tri = dist.simplices.raw, grad = dist.grads.raw.reshape( E, d * ( d + 1 ) ), lo = dist.bvh_lo.raw, hi = dist.bvh_hi.raw,
                         links = dist.bvh_links.raw, env = dist.envelope_data.raw )
        from .distributions.CodimMesh import CodimMesh
        if isinstance( dist, CodimMesh ):
            return self._card_codim( dist )
        if rho is not None:
            res = dict( kind = "const", rho = rho, conv_possible = isinstance( dist, Image ), min_scale = 0.0 )
            if isinstance( dist, Image ):
                geo = dist._grid_geometry()
                d, frame, origin, lo, hi = geo
                shape = np.asarray( dist.shape.value, dtype = int ).reshape( -1 )
                steps = [ float( np.sqrt( ( frame[ a ] ** 2 ).sum() ) * ( hi[ a ] - lo[ a ] ) / max( shape[ a ], 1 ) ) for a in range( d ) ]
                res[ "min_scale" ] = min( steps ) / 4
            return res
        if isinstance( dist, SumOfGaussians ):
            # ( 2D: `Density2D.cuh::DensGauss`; 3D: `Density3D.cuh::DensGauss3` )
            if int( dist.nb_dims.value ) != self.dim_count or self.dim_count not in ( 2, 3 ) or len( dist.sigmas.shape ) != 1 or dist.batch_axes:
                return None
            return dict( kind = "gauss", pos = dist.positions.raw, sigma = dist.sigmas.raw, mass = dist.weights.raw )
        if isinstance( dist, Image ) and self.dim_count == 3:
            return self._card_image3( dist )
        if isinstance( dist, Image ) and dist.is_polynomial and self.dim_count == 2:
            from .SdotPlanNd import _polynomial_image_2d
            q1 = _polynomial_image_2d( dist )
            if q1 is None:
                return None
            nx, ny, prm = q1
            kx, ky = prm[ : nx + 1 ], prm[ nx + 1 : nx + ny + 2 ]
            coeffs = prm[ nx + ny + 2 : ]
            tiles = self._card_periodic_tiles( [ kx, ky ] )
            if tiles is None:
                return None
            if tiles[ 0 ][ 1 ] is not None or tiles[ 1 ][ 1 ] is not None:
                ix = tiles[ 0 ][ 1 ] if tiles[ 0 ][ 1 ] is not None else np.arange( nx )
                iy = tiles[ 1 ][ 1 ] if tiles[ 1 ][ 1 ] is not None else np.arange( ny )
                coeffs = coeffs.reshape( nx, ny, -1 )[ ix ][ :, iy ].reshape( -1 )
                ( kx, _ ), ( ky, _ ) = tiles
                nx, ny = len( kx ) - 1, len( ky ) - 1
            mi = np.asarray( self.box_min, dtype = float ).reshape( -1 )
            ma = np.asarray( self.box_max, dtype = float ).reshape( -1 )
            tol = 1e-12 * max( float( np.abs( np.concatenate( [ kx, ky ] ) ).max() ), 1.0 )
            if mi[ 0 ] < kx[ 0 ] - tol or mi[ 1 ] < ky[ 0 ] - tol or ma[ 0 ] > kx[ -1 ] + tol or ma[ 1 ] > ky[ -1 ] + tol:
                return None                                  # ( the Green tables of a row assume the cells inside the image )
            return dict( kind = "image1", conv_possible = False, min_scale = 0.0, knots = np.concatenate( [ kx - kx[ 0 ], ky - ky[ 0 ] ] ),
                         coeffs = coeffs, geom = [ kx[ 0 ], ky[ 0 ], float( dist.degree ), 0.0, nx, ny ],
                         periodized = tiles[ 0 ][ 1 ] is not None or tiles[ 1 ][ 1 ] is not None )
        if isinstance( dist, Image ):
            try:
                geo = dist._grid_geometry()
                if geo is None or dist.batch_axes or dist.is_polynomial:      # ( the card integrates a constant per pixel )
                    return None
                d, frame, origin, lo, hi = geo
                shape = np.asarray( dist.shape.value, dtype = int ).reshape( -1 )
                if d != 2 or np.any( frame != np.diag( np.diag( frame ) ) ) or np.any( np.diag( frame ) <= 0 ):
                    return None
                if dist.knots.is_defined:
                    knots = np.asarray( dist.knots, dtype = float ).reshape( d, -1 )
                    for a in range( d ):
                        k = knots[ a, :shape[ a ] + 1 ]
                        if np.abs( np.diff( k ) - ( k[ -1 ] - k[ 0 ] ) / shape[ a ] ).max() > 1e-12 * max( abs( k[ -1 ] - k[ 0 ] ), 1e-300 ):
                            return None
                mi = np.asarray( self.box_min, dtype = float ).reshape( -1 )
                ma = np.asarray( self.box_max, dtype = float ).reshape( -1 )
            except ( TypeError, ValueError, RuntimeError ):
                return None
            f = np.diag( frame )
            x0 = origin + f * lo
            h = f * ( hi - lo ) / shape
            raw = dist.values.raw
            tiles = self._card_periodic_tiles( [ x0[ a ] + h[ a ] * np.arange( shape[ a ] + 1 ) for a in range( 2 ) ] )
            if tiles is None:
                return None
            periodized = any( t[ 1 ] is not None for t in tiles )
            if periodized:                               # ( the repeated pixels: a copy, the backend's indexing; uniform knots still )
                for a, ( _, idx ) in enumerate( tiles ):
                    if idx is not None:
                        raw = raw[ ( slice( None ), ) * a + ( idx, ) ]
                x0 = np.asarray( [ t[ 0 ][ 0 ] for t in tiles ] )
                shape = np.asarray( [ len( t[ 0 ] ) - 1 for t in tiles ] )
            x1 = x0 + h * shape
            tol = 1e-12 * max( float( np.abs( np.concatenate( [ x0, x1 ] ) ).max() ), 1.0 )
            if np.any( mi < x0 - tol ) or np.any( ma > x1 + tol ):
                return None                                  # the Green tables of a row assume the cells inside the image
            return dict( kind = "image", values = raw.T.reshape( -1 ), geom = [ x0[ 0 ], x0[ 1 ], h[ 0 ], h[ 1 ], shape[ 0 ], shape[ 1 ] ],
                         min_scale = float( min( h ) ) / 4, periodized = periodized )
        return None

    def _card_codim( self, dist ):
        """`_card_solve_density` of a `CodimMesh` ( `gpu/DensCodim2D.cuh`, `DensCodim3D.cuh`, `DensityHostCodim2D.cuh`, `...3D.cuh` ), or
        `None`: segments in 2D, segments or triangles in 3D. The envelope as a simplicial mesh with the distances at its corners, M with its
        hierarchy, and `geom = ( width, smoothed, blend factor, k )`, the blend's background being `factor * s` at the width `s`
        ( `sdotplan/convolved/CodimMesh.h`: `T0 2 mass( M ) / ( diag |box| )`, `T0 = 10` for lines, 1 for surfaces ), `k` the codimension
        ( the stages' norm ). Read on the host ( the envelope is built there )"""
        from loom.tensor.host import to_host
        d = self.dim_count
        K = int( dist.m_simplices.shape[ 1 ] )
        if d not in ( 2, 3 ) or ( d, K ) not in ( ( 2, 2 ), ( 3, 2 ), ( 3, 3 ) ) or dist.batch_axes or bool( float( np.asarray( dist.params )[ 1 ] ) ):
            return None
        h = lambda x, t = float: np.ascontiguousarray( np.asarray( to_host( getattr( x, "raw", x ) ) ), dtype = t )
        E = int( dist.simplices.shape[ 0 ] )
        prm = h( dist.params )
        blo, bhi = h( dist.bvh_lo ), h( dist.bvh_hi )
        ext = bhi[ 0 ] - blo[ 0 ]
        diag, vol = float( np.sqrt( ( ext ** 2 ).sum() ) ), float( np.prod( ext ) )
        mass = float( dist.m_integrals().sum() )
        factor = ( 10.0 if K == 2 else 1.0 ) * 2 * mass / ( diag * vol ) if len( prm ) > 3 and prm[ 3 ] != 0 else 0.0
        return dict( kind = "codim" if d == 2 else "codim3", conv_possible = True, min_scale = float( prm[ 0 ] ),
                     nodes = h( dist.nodes ), values = h( dist.values ), tri = h( dist.simplices, np.int32 ), grad = h( dist.grads ).reshape( E, d * ( d + 1 ) ),
                     lo = blo, hi = bhi, links = h( dist.bvh_links, np.int32 ), dists = h( dist.dists ),
                     m_nodes = h( dist.m_nodes ), m_rho = h( dist.m_rho ), m_seg = h( dist.m_simplices, np.int32 ), m_lo = h( dist.m_bvh_lo ),
                     m_hi = h( dist.m_bvh_hi ), m_links = h( dist.m_bvh_links, np.int32 ),
                     c_geom = np.asarray( [ float( prm[ 0 ] ), float( prm[ 2 ] != 0 ), factor, float( d - ( K - 1 ) ) ] ) )

    def _card_periodic_tiles( self, knots ):
        """THE IMAGE REPEATED BY A PERIODICITY, for the card ( whose cells walk the images of the seeds, out of the image itself, while
        its densities read one grid ): per axis `( knots, idx )`, the knots of the pixels that meet the start box ( `PeriodicSetup.start_lo
        / hi` ) and, for each, the pixel of the image it repeats ( `idx = None`: the axis as it is ). `[ ( k, None ), ... ]` without a
        periodicity ( or when the distribution repeats itself, `_periodized` ); `None` when the card can not: the group is not made of
        translations of the image's box along its axes ( a rotation, a skew lattice, a period that is not the image's extent ).

        The card then holds the repeated pixels ( the start box spans about two periods: up to `2^d` times the image ). The values are
        gathered with the backend's own indexing ( traced or not: the derivatives go back to the image )."""
        per = self._periodic
        if per is None or self._periodized:
            return [ ( k, None ) for k in knots ]
        if not per.translation_only:
            return None
        d = len( knots )
        B = np.asarray( per.lattice, dtype = float ).reshape( -1, d )
        period = [ None ] * d
        for b in B:
            scale = max( float( np.abs( b ).max() ), 1e-300 )
            ax = np.nonzero( np.abs( b ) > 1e-12 * scale )[ 0 ]
            if len( ax ) != 1 or period[ ax[ 0 ] ] is not None:
                return None
            a = int( ax[ 0 ] )
            ext = float( knots[ a ][ -1 ] - knots[ a ][ 0 ] )
            if abs( abs( float( b[ a ] ) ) - ext ) > 1e-10 * ext:
                return None
            period[ a ] = ext
        res = []
        for a in range( d ):
            k = np.asarray( knots[ a ], dtype = float )
            if period[ a ] is None:
                res.append( ( k, None ) )
                continue
            L, lo, hi = period[ a ], float( per.start_lo[ a ] ), float( per.start_hi[ a ] )
            tol = 1e-12 * max( abs( lo ), abs( hi ), L )
            m0, m1 = int( np.floor( ( lo - k[ 0 ] ) / L ) ) - 1, int( np.ceil( ( hi - k[ 0 ] ) / L ) ) + 1
            kk, idx = [], []
            for m in range( m0, m1 + 1 ):
                for i in range( len( k ) - 1 ):
                    a0, a1 = k[ i ] + m * L, k[ i + 1 ] + m * L
                    if a1 > lo + tol and a0 < hi - tol:
                        if not kk:
                            kk.append( a0 )
                        kk.append( a1 )
                        idx.append( i )
            res.append( ( np.asarray( kk ), np.asarray( idx, dtype = np.int64 ) ) )
        return res

    def _card_image3( self, dist ):
        """`_card_solve_density` of a 3D `Image` ( degree 0 to 3, `gpu/DensImage3D.cuh` ), or `None`: a diagonal frame, any knots, the
        domain inside the grid. The geometry is read on the host; the values are handed over as the backend holds them ( no copy:
        traced or not )"""
        if dist.batch_axes or ( dist.is_polynomial and ( dist.degree not in ( 1, 2, 3 ) or not dist.coeffs.is_defined ) ):
            return None
        try:
            geo = dist._grid_geometry()
            if geo is None:
                return None
            d, frame, origin, lo, hi = geo
            shape = np.asarray( dist.shape.value, dtype = int ).reshape( -1 )
            f = np.diag( frame )
            if d != 3 or np.any( frame != np.diag( f ) ) or np.any( f <= 0 ):
                return None
            if dist.knots.is_defined:
                from loom.tensor.host import to_host
                kn = np.asarray( to_host( dist.knots.raw ), dtype = float ).reshape( 3, -1 )
            else:
                kn = np.stack( [ np.arange( shape.max() + 1, dtype = float ) ] * 3 )
            knots = [ origin[ a ] + f[ a ] * kn[ a, : shape[ a ] + 1 ] for a in range( 3 ) ]
            steps = [ ( k[ -1 ] - k[ 0 ] ) / len( k[ 1: ] ) for k in knots ]
            tiles = self._card_periodic_tiles( knots )
            if tiles is None:
                return None
            knots = [ t[ 0 ] for t in tiles ]
            mi = np.asarray( self.box_min, dtype = float ).reshape( -1 )
            ma = np.asarray( self.box_max, dtype = float ).reshape( -1 )
        except ( TypeError, ValueError, RuntimeError ):
            return None
        tol = 1e-12 * max( float( max( np.abs( k ).max() for k in knots ) ), 1.0 )
        if any( mi[ a ] < knots[ a ][ 0 ] - tol or ma[ a ] > knots[ a ][ -1 ] + tol for a in range( 3 ) ):
            return None                                  # ( the pixels are found from the knots: the cells inside the grid )
        if any( np.any( np.diff( k ) <= 0 ) for k in knots ):
            return None
        raw = dist.coeffs.raw if dist.is_polynomial else dist.values.raw
        if any( t[ 1 ] is not None for t in tiles ):     # ( the repeated pixels: a copy, the backend's indexing )
            for a, ( _, idx ) in enumerate( tiles ):
                if idx is not None:
                    raw = raw[ ( slice( None ), ) * a + ( idx, ) ]
            shape = np.asarray( [ len( k ) - 1 for k in knots ] )
        return dict( kind = f"image3p{ dist.degree }" if dist.is_polynomial else "image3", conv_possible = not dist.is_polynomial,
                     min_scale = min( steps ) / 4, values = raw, knots = np.concatenate( knots ), shape = [ int( x ) for x in shape ],
                     blur = False, periodized = any( t[ 1 ] is not None for t in tiles ) )

    def _card_call( self, name, variant, rho, facets = False, moments = False, with_vjp = True ):
        """the measures ( and per `facets` / `moments` the laplacian's CSR, the barycentres and costs ) on the card"""
        n, d = int( self.nb_points.value ), self.dim_count
        ns = "sdot::gpu2d" if d == 2 else "sdot::gpu3d"
        res = RealTensor[ self.num_point ]()
        kwargs = dict( power_diagram = self, density = RealTensor( np.float64( rho ) ), res = loom.out( res ) )
        lap = mom = None
        if facets:
            lap = _CardLaplacian( nb_rows = n + 1, nb_points = n )
            kwargs[ "lap" ] = loom.out( lap, capacities = { "nb_nnz": card_nnz_capacity( n, d ) } )
        if moments:
            mom = _CardMoments( nb_points = n, nb_dims = d )
            kwargs[ "mom" ] = loom.out( mom )
        # the cells' limits cross as attributes of the call, not in its text: one compiled kernel for every size ( `overflow_warps`
        # depends on `n` in 3D )
        limits = "SI( args.inputs.max_vertices ), SI( args.inputs.overflow_warps )"
        kwargs.update( max_vertices = int( self.card_max_vertices ), overflow_warps = int( self._card_overflow_warps( variant ) ) )
        if d == 3:
            includes = [ "sdot/gpu/Cell3D.cuh" ]
        else:
            includes = [ "sdot/gpu/Laplacian2D.cuh" if ( facets or moments ) else "sdot/gpu/Cell2D.cuh" ]
        if facets or moments:
            out = " | ".join( [ f"{ ns }::MEASURES" ] + [ f"{ ns }::FACETS" ] * facets + [ f"{ ns }::MOMENTS" ] * moments )
            fwd = ( f"{ ns }::cells<{ variant }, { out }>( queue, args.inputs.power_diagram, args.outputs.res, "
                    f"{ 'args.outputs.lap' if facets else '0' }, { 'args.outputs.mom' if moments else '0' }, args.errors, args.allocator, "
                    f"args.inputs.density, { limits } );" )
        else:
            fwd = ( f"{ ns }::measures<{ variant }>( queue, args.inputs.power_diagram, args.outputs.res, "
                    f"args.errors, args.allocator, args.inputs.density, { limits } );" )
        kernels = [ FfiCode.inline( fwd, includes = includes, allocator = True ) ]
        if with_vjp:
            kernels.append( FfiCode.inline(
                f"{ ns }::measures_vjp<{ variant }>( queue, args.inputs.power_diagram, args.grad_of_outputs.res, "
                "args.grad_of_inputs.power_diagram.sorted_positions, args.grad_of_inputs.power_diagram.sorted_weights, "
                f"args.errors, args.allocator, args.inputs.density, { limits } );"
                # the seeds only: the density of the card is a constant
                " args.inputs.power_diagram.measures_computed_grads( args.computed_grads.from_res.power_diagram );",
                includes = includes, allocator = True ) )
        loom.ffi_call( name, *kernels, failures = self._card_failures(), **kwargs )
        return res, lap, mom

    def _measures_on_card( self ):
        v = self._card_variant()
        if v is None:
            return None
        return self._card_call( f"power_diagram_measures_card_{ self.dim_count }d", *v )[ 0 ]

    def _card_laplacian_solve( self, rhs, linear_solver ):
        """`laplacian_solve` ON THE CARD ( `gpu/Newton2D.cuh::laplacian_solve` ): the diagram at its weights with its facets, the
        laplacian in ranks, the card's linear solver in double ( `"cholesky"`: the CPU's on a copy ), the CPU's gauge
        `x[ 0 ] = 0`. Differentiable with respect to `rhs` ( `L` is symmetric: the backward is the same call ), and a `vmap` of `rhs`
        is one diagram, one matrix and a solve per item. With groups, the roots' laplacian ( the members' cells by their own pass ).
        `None` when the card does not take this diagram ( see `_build_card` )."""
        from .SdotPlanNd import _CARD_OPTIONS, _CARD_MG_PACK, _CardSolveWork, _LIN, card_density_call, card_facet_capacity
        if not self._card_takes( solver = True ) or self._periodic is not None or self.sink_weight.is_defined:
            return None
        dens = self._card_solve_density()
        d = self.dim_count
        if dens is None:
            return None
        n = int( self.nb_points.value )
        nodes = int( self.tree.nb_bsp_nodes.value )
        variant = card_variant_for( 64, n, nodes, d )
        overflow_warps = self._card_overflow_warps( variant )
        opts = [ 0.0 ] * len( _CARD_OPTIONS )
        def put( name, v ):
            opts[ _CARD_OPTIONS.index( name ) ] = float( v )
        lin_kind = 2 if linear_solver == "cholesky" else 0 if linear_solver == "cg" else 1
        put( "lin", lin_kind ); put( "host_method", _LIN[ linear_solver ] )
        put( "mg_shift", ( _CARD_MG_PACK[ d ].bit_length() - 1 ) if lin_kind != 2 else 0 )
        for name, v in zip( ( "img_x0", "img_y0", "img_hx", "img_hy", "img_nx", "img_ny" ), dens.get( "geom", [ 0.0 ] * 6 ) ):
            put( name, v )
        options = RealTensor[ Axis( ShapeVar( len( _CARD_OPTIONS ) ), name = "num_card_opt" ) ]( np.asarray( opts, dtype = np.float64 ) )
        dens_expr, dens_args = card_density_call( dens, d )
        limits = "SI( inputs.max_vertices ), SI( inputs.overflow_warps )"       # ( attributes of the call, see `_card_call` )
        x = RealTensor[ self.num_point ]()
        b = RealTensor[ self.num_point ]( getattr( rhs, "raw", rhs ) )
        w = RealTensor[ self.num_point ]( self.weights.raw )
        code = lambda src, dst, backward = False: FfiCode.inline(
            "auto &inputs = args.inputs; auto &outputs = args.outputs;\n"
            + ( "auto &grad_of_inputs = args.grad_of_inputs; auto &grad_of_outputs = args.grad_of_outputs;\n" if backward else "" )
            + f"sdot::gpu2d::laplacian_solve<{ variant }, { 'false' if backward else 'true' }>( queue, batch_axes, inputs.power_diagram, inputs.w, { src }, inputs.options, { dst }, "
              f"outputs.work, args.errors, args.allocator, { dens_expr }, { limits } );"
            + ( "\nargs.computed_grads.from_x.rhs = true;" if backward else "" ),
            includes = [ "sdot/gpu/Newton2D.cuh" ], sources = [ "sdot/sdotplan/Linear.cpp" ], externals = [ "eigen" ], allocator = True )
        loom.ffi_call(
            f"power_diagram_card_laplacian_solve_{ d }d_{ dens[ 'kind' ] }",
            code( "inputs.rhs", "outputs.x" ),
            # the adjoint of `rhs -> x` is itself ( `L` symmetric )
            code( "grad_of_outputs.x", "grad_of_inputs.rhs", backward = True ),
            failures = self._card_failures(),
            power_diagram = self,
            w = w,
            rhs = b,
            options = options,
            max_vertices = int( self.card_max_vertices ),
            overflow_warps = int( overflow_warps ),
            **dens_args,
            x = loom.out( x ),
            work = loom.out( _CardSolveWork(), capacities = { "nb_facets": card_facet_capacity( n, d ) } ),
        )
        return x

    def _card_cells( self, facets = True, moments = False ):
        """THE CELLS ON THE CARD, and what Newton makes of them ( a test and bench hook; `SdotPlanNd` calls the C++ of
        `Laplacian2D.cuh` directly ): a dict with `measures` ( user order ), and per the flags `row`, `col`, `val`, `dia`
        -- the laplacian's CSR IN RANKS ( the tree's order, `tree.seed_indices` maps a rank to a seed ), `nnz` --,
        `bary` and `cost` ( user order ). Not differentiable: the facets are what the adjoint is made of. `None` if the
        card does not take this diagram."""
        v = self._card_variant()
        if v is None:
            return None
        res, lap, mom = self._card_call( f"power_diagram_cells_card_{ self.dim_count }d", *v, facets = facets, moments = moments, with_vjp = False )
        out = dict( measures = res )
        if lap is not None:
            nnz = int( np.asarray( lap.nb_nnz.value ).reshape( -1 )[ 0 ] )
            out.update( row = lap.row, col = lap.col, val = lap.val, dia = lap.dia, nnz = nnz )
        if mom is not None:
            out.update( bary = mom.bary, cost = mom.cost )
        return out

    def _gather( self, seeds ):
        """`seeds[ seed_indices ]`, through the backend: a tracer stays a tracer, and the derivative
        with respect to what we gather comes back through here on its own"""
        return take_rows( seeds, self._order )

    def _scatter( self, sorted_values ):
        """the inverse: what is stored in tree order, put back in the user's order"""
        return sorted_values[ self._rank_of ]

    # ---- what the user reads and writes ------------------------------------------------------------

    @property
    def positions( self ):
        """`[ n, d ]`, in the user's order -- a NEW tensor, gathered from the storage ( as given, see `PowerDiagram.positions` )"""
        return self._given_positions( self._stored_positions() )

    def _stored_positions( self ):
        return RealTensor[ self.num_point, self.dim ]( self._scatter( self.sorted_positions.raw ) )

    @positions.setter
    def positions( self, positions ):
        """new positions: the tree is rebuilt on them ( so concrete values are needed )"""
        if self.group_rep.is_defined:
            raise NotImplementedError( "positions of a diagram with groups: build a new `PowerDiagram` ( its groups are found for its positions )" )
        pos = self._folded_positions( positions )
        w = self.sorted_weights.raw[ self._rank_of ] if self.sorted_weights.is_defined else None
        for name, value in self._init_seeds( pos, w, None ).items():
            setattr( self, name, value )
        self._dom_cell = None

    @property
    def weights( self ):
        """`[ n ]` in the user's order, or an `Unbound` tensor ( `is_defined == False` )
        when the diagram carries none -- the same thing `PowerDiagram_Plain` stores"""
        res = RealTensor[ self.num_point ]()
        if self.sorted_weights.is_defined:
            res.set( self._scatter( self.sorted_weights.raw ) )
        return res

    @weights.setter
    def weights( self, weights ):
        """new weights: the seeds do not move, nor does the tree -- only the affine majorant of the weights of each node
        becomes stale. It is redone, in one call over the nodes, before the next call that reads this diagram
        ( `ffi_before_call` ), unless that call is the rings' ( `_measures_by_sweep` ): they need the majorants only for the
        cells that walk, and redo them themselves if any does"""
        if self.group_rep.is_defined:
            raise NotImplementedError( "weights of a diagram with groups: build a new `PowerDiagram` ( the outer and virtual weights come from them )" )
        self.sorted_weights = self._gather( weights )
        self._majorants_stale = True

    def ffi_before_call( self ):
        """loom's hook, before a call reads this diagram: the majorants of the tree brought up to date if a weights setter left
        them stale -- not for the rings' call, which does without them"""
        if getattr( self, "_majorants_stale", False ) and not getattr( self, "_units_for_sweep", False ):
            self._fresh_majorants()

    def _fresh_majorants( self ):
        """the tree's majorants at the current weights ( `AaBsp.refresh_weight_majorants` ), if a weights setter left them stale"""
        if getattr( self, "_majorants_stale", False ):
            self.tree.refresh_weight_majorants( self.sorted_positions, self.sorted_weights )
            self._majorants_stale = False

    def _ranks_of_items( self ):
        return self._rank_of

    def _user_order( self, stored ):
        return self._scatter( stored )

    def _stored_group_members( self, members ):
        """the group members in the tree's order: the values gathered ( differentiable ), the indices turned into ranks"""
        rank_of, order = self._rank_of, self._order
        if not isinstance( rank_of, np.ndarray ):        # ( a tree built on the card: its order read back, once )
            if loom.is_traced( getattr( rank_of, "raw", rank_of ) ) or loom.is_traced( order ):
                raise NotImplementedError( "groups: the tree's order is traced ( a tree built on the card under a trace ): build the tree on the host" )
            from loom.tensor.host import to_host
            rank_of = np.asarray( to_host( getattr( rank_of, "raw", rank_of ) ) ).reshape( -1 ).astype( np.int64 )
            order = np.asarray( to_host( order ) ).reshape( -1 ).astype( np.int64 )
        res = {}
        for name, value in members.items():
            if name in ( "group_rep", "group_next" ):
                res[ name ] = rank_of[ np.asarray( value )[ order ] ].astype( np.int32 )
            elif name == "group_parent":                 # ( an aggregate number: the aggregates are not sorted )
                res[ name ] = np.asarray( value )[ order ].astype( np.int32 )
            elif name.startswith( "group_agg_" ):
                res[ name ] = value
            else:
                res[ name ] = self._gather( value )
        return res

    # ---- what the `SdotPlanNd` solver writes -------------------------------------------------------------

    def _solver_weights_call( self ):
        """`( C++ expression of the diagram with WRITABLE weights, kwargs of the call, what has to be
        taken back afterwards )`: the sorted weights and the tree majorants are OUTPUTS of the call
        ( `PowerDiagram_Bsp.h::with_weights` ), which `_solver_weights_after` adopts"""
        sw = RealTensor[ self.num_point ]()
        wa = RealTensor[ self.tree.num_bsp_node, self.tree.dim ]()
        wb = RealTensor[ self.tree.num_bsp_node ]()
        args = dict( sorted_weights_out = sw, node_wa_out = wa, node_wb_out = wb )
        expr = ( "inputs.power_diagram.with_weights( outputs.sorted_weights_out, outputs.node_wa_out, "
                 "outputs.node_wb_out" )
        # the memory too ( `memory > 0` ): the solver redoes it at each sweep, in two fresh
        # outputs that it initializes from the previous memories
        if self.memo_counts.is_defined:
            nbrs = IntTensor[ self.num_point, self.num_memo, dict( size = 32 ) ]()
            counts = IntTensor[ self.num_point, dict( size = 32 ) ]()
            args.update( memo_nbrs_out = nbrs, memo_counts_out = counts )
            expr += ", outputs.memo_nbrs_out, outputs.memo_counts_out"
        # the markers carry the role: there is no side list of paths any more.
        return ( expr + " )", { n: loom.out( t ) for n, t in args.items() }, args )

    #: `measures` by the solver's sweep where it can ( `_measures_by_sweep` ); `False`: always the per-cell kernel
    use_sweep = True

    def _sweep_takes( self ):
        """whether a `measures` of this diagram goes through `_measures_by_sweep`: the CPU, 2D or 3D in double, no periodicity
        ( the rings name images otherwise ), no groups, sink nor radial integrand, and nothing to differentiate ( no tracer, no
        torch tensor that requires its gradient: the sweep has no adjoint, the per-cell kernel has one )"""
        if not self.use_sweep or self.dim_count not in ( 2, 3 ) or os.environ.get( "SDOT_SWEEP" ) == "0":
            return False
        if not loom.resolved_device().is_cpu or self._periodic is not None or fp_size( self.kernel_dtype ) != 64:
            return False
        if self.group_rep.is_defined or self.sink_weight.is_defined or self.radial_eps.is_defined:
            return False
        vals = [ self.sorted_positions.raw, self.sorted_weights.raw if self.sorted_weights.is_defined else None ]
        for name in ( "bnd_directions", "bnd_offsets", "box_min", "box_max", "start_vertices" ):     # ( the domain too )
            t = getattr( self, name, None )
            if t is not None and getattr( t, "is_defined", True ):
                vals.append( getattr( t, "raw", t ) )
        if self.distribution is not None:
            vals += [ getattr( v, "raw", None ) for v in vars( self.distribution ).values() ]
        return not any( v is not None and ( loom.is_traced( v ) or getattr( v, "requires_grad", False ) ) for v in vals )

    def _measures_by_sweep( self ):
        """THE MEASURES BY THE SOLVER'S SWEEP ( `sdotplan/Sweep.h` ), the graph of the previous call as its guess: the cells by the
        rings ( `Rings2D.h`, `Rings3D.h` ), proved by the zones, the walk in the tree for those the rings cannot make. The graph
        goes from one call to the next in `_ring_graph` ( `sdotplan/GraphGuess.h` ): its CSR, what the next sweep may skip, and
        the weights it was made at -- 2D ~45 bytes per seed, 3D ~80 ( the neighbour memory, `[ n, 32 ]`, was 128 ). On the first
        call there is none, and every cell walks. The same measures as the per-cell kernel, to the rounding of the cuts' order.
        `None` when this diagram is not one for it ( `_sweep_takes` )."""
        if not self._sweep_takes():
            return None
        n = int( self.nb_points.value )
        prev = getattr( self, "_ring_graph", None )
        # THE FIRST CALL, no graph yet, by the per-cell kernel: faster than a sweep that would walk every cell ( 2D 140 against
        # 180 ns per seed, Mac, 2e5, 14 threads ), and it writes the neighbour memory when there is one ( 3D by default ), which
        # the next call takes as its graph. With no memory, the second call walks inside the sweep, which keeps the graph
        memo = None
        if prev is None:
            if not getattr( self, "_measured_once", False ):
                self._measured_once = True
                return None
            if self.memo_counts.is_defined:
                memo = ( self.memo_nbrs.raw, self.memo_counts.raw )
        # the capacity of the neighbours: the last one while what the last call needed fits, else that need and a margin ( at
        # first a uniform cloud's mean, 2D 6, 3D 15.5 ), rounded up on a grid of ratio 2^(1/8): a shape that changed at every
        # call would make every call a new one for the framework. Past it, the graph saved is cut: the cells beyond walk next
        # time, nothing else is lost
        need = prev[ "need" ] if prev is not None else { 2: 7, 3: 17 }[ self.dim_count ] * n
        if prev is not None and need <= prev[ "cap" ]:
            cap = prev[ "cap" ]
        else:
            cap = int( math.ceil( 2 ** ( math.ceil( 8 * math.log2( max( need * 1.05, 64 ) ) ) / 8 ) ) )
        num_nb = Axis( ShapeVar( cap ), name = "num_ring_nb" )
        num_off = Axis( ShapeVar( n + 1 ), name = "num_ring_off" )
        out = dict( g_off = IntTensor[ num_off, dict( size = 32 ) ](), g_nb = IntTensor[ num_nb, dict( size = 32 ) ](),
                    g_lvl = IntTensor[ self.num_point, dict( size = 32 ) ](), g_slack = RealTensor[ self.num_point, dict( size = 32 ) ](),
                    g_wprev = RealTensor[ self.num_point, dict( size = 64 ) ](), g_need = IntTensor[ Axis( ShapeVar( 1 ), name = "num_one" ), dict( size = 32 ) ]() )
        res = RealTensor[ self.num_point ]()
        weighted = self.sorted_weights.is_defined
        dist_expr, _, dist_kwargs = self._dist_for()
        # ( the walk's memory, if a walk wrote one, is not read: the graph is a better guess, and the sweep's diagram reads it
        # read-only -- it goes )
        self.memo_nbrs = None
        self.memo_counts = None
        self._units_for_sweep = True                     # ( the engine's variant: with weights, whatever this diagram holds )
        # the majorants: those of the tree hold for the weights of the previous call if this diagram adopted them then ( and nothing
        # redid them since ): shifted by how much the weights moved ( `Sweep::shift_majorants` ), else redone in the call
        shift = weighted and prev is not None and self._maj_adopted is not None and self.tree.node_wb is self._maj_adopted
        maj = dict( wa = RealTensor[ self.tree.num_bsp_node, self.tree.dim ](), wb = RealTensor[ self.tree.num_bsp_node ](),
                    acc_in = self._maj_acc if shift else RealTensor[ Axis( ShapeVar( 1 ), name = "num_one" ) ]( np.full( 1, -1.0 ) ),
                    acc = RealTensor[ Axis( ShapeVar( 1 ), name = "num_one" ) ]() )
        try:
            self._sweep_call( res, out, prev, memo, weighted, dist_expr, dist_kwargs, maj )
        finally:
            self._units_for_sweep = False
        if weighted:                                     # ( they hold for these weights, loosened by `acc` )
            self.tree.node_wa = maj[ "wa" ].raw
            self.tree.node_wb = maj[ "wb" ].raw
            self.tree._majorant_weights = None
            self._majorants_stale = False
            self._maj_adopted = self.tree.node_wb
            self._maj_acc = maj[ "acc" ]
        from loom.tensor.host import to_host
        self._ring_graph = { k: v.raw for k, v in out.items() if k != "g_need" }
        self._ring_graph[ "need" ] = int( np.asarray( to_host( out[ "g_need" ].raw ) ).reshape( -1 )[ 0 ] )
        self._ring_graph[ "cap" ] = cap
        return res

    def _sweep_call( self, res, out, prev, memo, weighted, dist_expr, dist_kwargs, maj ):
        nt = "std::max( queue.nb_workers(), 1 )"
        loom.ffi_call(
            "power_diagram_measures_sweep",
            FfiCode.inline( includes = [ "sdot/sdotplan/Sweep.h" ], code = "\n".join( [
                "auto &inputs = args.inputs; auto &outputs = args.outputs;",
                "auto pd_sw = inputs.power_diagram.with_weights( outputs.sorted_weights_out, outputs.node_wa_out, outputs.node_wb_out );",
                f"const auto &dist_sw = { dist_expr };",
                "sdotplan::Sweep<DECAYED_TYPE_OF( pd_sw ),DECAYED_TYPE_OF( inputs.dom_cell ),DECAYED_TYPE_OF( dist_sw ),double> "
                f"sw( queue, pd_sw, inputs.power_diagram, inputs.dom_cell, dist_sw, SI( { int( self._scratch_capacity ) } ) );",
                "constexpr SI off = DECAYED_TYPE_OF( sw )::off;",
                "const SI n = pd_sw.nb_seeds();",
                "std::vector<double> w( n + off, 0.0 ), a;",
                ( f"queue.run_threads( { nt }, [&]( int t ) {{ const int nt = { nt }; "
                  "for ( SI k = SI( ( long long ) n * t / nt ); k < SI( ( long long ) n * ( t + 1 ) / nt ); ++k ) "
                  "w[ off + pd_sw.user_id( k ) ] = double( inputs.power_diagram.sorted_weights( k ) ); } );"
                  if weighted else "" ),
                ( "sw.load_graph( inputs.p_off, inputs.p_nb, inputs.p_lvl, inputs.p_slack, inputs.p_wprev );" if prev is not None else
                  "sw.load_graph_memo( inputs.m_nbrs, inputs.m_counts );" if memo is not None else "" ),
                "sw.set_weights( w );",
                "sw.shift_majorants( inputs.power_diagram, double( inputs.maj_acc_in( 0 ) ) );" if weighted else "",
                "sw.measures( a );",
                "sw.save_graph( outputs.g_off, outputs.g_nb, outputs.g_lvl, outputs.g_slack, outputs.g_wprev, outputs.g_need );",
                "outputs.maj_acc( 0 ) = sw.maj_shift;" if weighted else "",
                f"queue.run_threads( { nt }, [&]( int t ) {{ const int nt = { nt }; "
                "for ( SI i = SI( ( long long ) n * t / nt ); i < SI( ( long long ) n * ( t + 1 ) / nt ); ++i ) outputs.res( i ) = a[ off + i ]; } );",
            ] ) ),
            power_diagram = self,
            dom_cell = self._domain_cell(),
            res = loom.out( res ),
            sorted_weights_out = loom.out( RealTensor[ self.num_point ]() ),
            node_wa_out = loom.out( maj[ "wa" ] ),
            node_wb_out = loom.out( maj[ "wb" ] ),
            **( dict( maj_acc_in = maj[ "acc_in" ], maj_acc = loom.out( maj[ "acc" ] ) ) if weighted else {} ),
            **{ k: loom.out( v ) for k, v in out.items() },
            **( { "p_" + k[ 2: ]: v for k, v in prev.items() if k.startswith( "g_" ) } if prev is not None else {} ),
            **( { "m_nbrs": memo[ 0 ], "m_counts": memo[ 1 ] } if memo is not None else {} ),
            has_dynamic_capacity = False,
            **dist_kwargs,
        )

    def _measures_sequence( self, weights ):
        """`K` diagrams on these seeds, one per row of `weights` ( `[ K, n ]`, user order ), in ONE call, the way the solver
        makes them ( `sdotplan/Sweep.h`: the first by the walk, the next ones by the rings from the previous graph, `Rings2D.h`,
        `Rings3D.h` ). Returns `( masses [ K, n ], seconds [ K ] )`: the mass of each cell, and the time of each diagram
        ( weights set, majorants redone when a walk needs them, the cells ). The diagram's own weights are not changed.
        For the benchmarks: the cost of a diagram when the previous one is known."""
        W = np.ascontiguousarray( np.asarray( getattr( weights, "raw", weights ), dtype = np.float64 ) )
        if W.ndim != 2 or W.shape[ 1 ] != int( self.nb_points.value ):
            raise ValueError( f"weights: [ K, { int( self.nb_points.value ) } ] expected, got { list( W.shape ) }" )
        seq = Axis( ShapeVar( W.shape[ 0 ] ), name = "num_seq" )
        masses = RealTensor[ seq, self.num_point ]()
        seconds = RealTensor[ seq ]()
        dist_expr, _, dist_kwargs = self._dist_for()
        pd_expr, pd_kwargs, _ = self._solver_weights_call()
        loom.ffi_call(
            "power_diagram_sequence",
            # host code, like the solver's ( `SdotPlanNd._build` ): it drives its own threads through `Sweep`
            FfiCode.inline( includes = [ "sdot/sdotplan/Sweep.h" ], code = "\n".join( [
                "auto &inputs = args.inputs; auto &outputs = args.outputs;",
                f"auto pd_seq = { pd_expr };",
                f"const auto &dist_seq = { dist_expr };",
                "sdotplan::Sweep<DECAYED_TYPE_OF( pd_seq ),DECAYED_TYPE_OF( inputs.dom_cell ),DECAYED_TYPE_OF( dist_seq ),double> "
                f"sw( queue, pd_seq, inputs.power_diagram, inputs.dom_cell, dist_seq, SI( { int( self._scratch_capacity ) } ) );",
                "constexpr SI off = DECAYED_TYPE_OF( sw )::off;",
                "const SI n = pd_seq.nb_seeds(), K = SI( inputs.seq_weights.shape( 0 ) );",
                "std::vector<double> w( n + off, 0.0 ), a;",
                "for ( SI q = 0; q < K; ++q ) {",
                "    for ( SI i = 0; i < n; ++i ) w[ off + i ] = double( inputs.seq_weights( q, i ) );",
                "    const double t0 = sdotplan::now();",
                "    sw.set_weights( w );",
                "    sw.measures( a );",
                "    outputs.seq_seconds( q ) = sdotplan::now() - t0;",
                "    for ( SI i = 0; i < n; ++i ) outputs.seq_masses( q, i ) = a[ off + i ];",
                "}",
            ] ) ),
            power_diagram = self,
            dom_cell = self._domain_cell(),
            seq_weights = RealTensor[ seq, self.num_point ]( W ),
            seq_masses = loom.out( masses ),
            seq_seconds = loom.out( seconds ),
            has_dynamic_capacity = False,
            **pd_kwargs,
            **dist_kwargs,
        )
        return masses, seconds

    def _solver_weights_after( self, produced ):
        # the TENSORS, whose storage is adopted as it is ( a buffer would go through `loom.array`, which brings a concrete
        # device array back to the host )
        self.sorted_weights = produced[ "sorted_weights_out" ]
        self.tree.node_wa = produced[ "node_wa_out" ]
        self.tree.node_wb = produced[ "node_wb_out" ]
        self._majorants_stale = False                    # ( the solver's are those of its weights )
        if "memo_counts_out" in produced:
            self.memo_nbrs = produced[ "memo_nbrs_out" ].raw
            self.memo_counts = produced[ "memo_counts_out" ].raw

    def _grad_seeds_expr( self ):
        return "grad_of_inputs.power_diagram.sorted_positions, grad_of_inputs.power_diagram.sorted_weights"


# ---- the card's variants and work buffers ( see `PowerDiagram_Bsp._card_variant` ) ---------------------------------

def card_cells_enabled( flag = True ):
    """whether the card's dedicated cells may take a call: `flag` ( `use_card_cells` ), `SDOT_CARD_CELLS` not `0`, a CUDA device"""
    import os
    if not flag or os.environ.get( "SDOT_CARD_CELLS", "1" ).lower() in ( "0", "no", "false", "off" ):
        return False
    return bool( getattr( loom.resolved_device(), "is_cuda_gpu", False ) )


def card_variant_for( kernel_fp_size, nb_seeds, nb_nodes, dim = 2, kids = False ):
    """THE C++ VARIANT of the card kernel, chosen from the inputs ( `sdot::gpu2d::Variant< TK, TR, TN, MAX_HEIGHT >`, or
    `sdot::gpu3d::Variant` with the same parameters for the 3D cells ):

      * `TK` the kernel's float ( `kernel_dtype` );
      * `TR` a rank / cut identifier: `int` while the seeds and the four box sides fit in it, `long long` beyond;
      * `TN` a node index: `int` while the nodes do ( a perfect tree of depth 31 ), `long long` beyond;
      * `MAX_HEIGHT` the walk's stack, one slot per height ( and a bit per height in its mask ): 32, or 64 past a depth
        of 32 -- no depth limit below the 2^64 nodes that no memory holds anyway.

    The depth is that of the perfect binary tree of `nb_nodes = 2^depth - 1` nodes ( `AaBsp`, preorder )."""
    depth = int( nb_nodes ).bit_length()
    if depth > 64:
        raise ValueError( f"a BSP tree of depth { depth }: past what a 64-bit node index addresses" )
    tk = "float" if int( kernel_fp_size ) == 32 else "double"
    tr = "int" if int( nb_seeds ) <= 2 ** 31 - 9 else "long long"
    tn = "int" if int( nb_nodes ) <= 2 ** 31 - 1 else "long long"
    height = 32 if depth <= 32 else 64
    if int( dim ) not in ( 2, 3 ):
        raise ValueError( f"the card's cells are 2D or 3D ( not { dim }D )" )
    if kids:                                             # explicit children ( the Morton tree, 2D ): levels, not heights
        import os
        return f"sdot::gpu2d::Variant<{ tk }, { tr }, { tn }, { int( os.environ.get( 'SDOT_CARD_MORTON_HEIGHT', '64' ) ) }, true>"
    return f"sdot::gpu{ int( dim ) }d::Variant<{ tk }, { tr }, { tn }, { height }>"


def card_overflow_warps_for( variant, nb_seeds, max_vertices, warps = 64, max_bytes = 256 << 20 ):
    """THE SLOTS OF THE LAST PASS ( `Cell2D.cuh::Overflow`, `Cell3D.cuh::Slots` ): `warps` cells at once, fewer when `warps`
    slots of the per-cell limit would take more than `max_bytes` of the call's pool, at least one block of four. In 2D a
    slot holds `min( max_vertices, n + 4 )` vertices ( a cell of `n` seeds in a box has at most `n + 3` ), each five reals
    of the kernel and two cut identifiers ( `WarpCell::bytes_for` ); in 3D `min( max_vertices, 2 n + 8 )` vertices of
    seven reals of the kernel, three doubles and thirteen `int`, and half as many cuts ( `MemCell::bytes_for` ). The cells
    past the slots wait for one to be free, so the number of slots is a matter of speed on the rare cells that get there,
    never of correctness."""
    tk, tr = variant.split( "<" )[ 1 ].split( "," )[ :2 ]
    fk, fr = ( 4 if tk.strip() == "float" else 8 ), ( 4 if tr.strip() == "int" else 8 )
    if "gpu3d" in variant:
        per_vertex = 7 * fk + 24 + 52 + ( fr + 36 ) // 2 + 1
        cap = max( 64, min( int( max_vertices ), 2 * int( nb_seeds ) + 8 ) )
        fit = int( max_bytes ) // ( cap * per_vertex )
        return int( max( 4, min( int( warps ), fit ) ) )
    per_vertex = 5 * fk + 2 * fr
    cap = max( 4, min( int( max_vertices ), int( nb_seeds ) + 4 ) )
    fit = int( max_bytes ) // ( cap * per_vertex )
    return int( max( 4, min( int( warps ), fit ) ) )


def card_overflow_slot_bytes( variant, nb_seeds, max_vertices ):
    """the bytes of ONE slot of the last pass ( `Cell2D.cuh::WarpCell::bytes_for`, `Cell3D.cuh::MemCell::bytes_for` ) for
    this variant: what `CardMemory` counts per slot"""
    tk, tr = variant.split( "<" )[ 1 ].split( "," )[ :2 ]
    fk, fr = ( 4 if tk.strip() == "float" else 8 ), ( 4 if tr.strip() == "int" else 8 )
    if "gpu3d" in variant:
        capv = max( 64, min( int( max_vertices ), 2 * int( nb_seeds ) + 8 ) )
        capc = capv // 2 + 64
        a16 = lambda b: ( b + 15 ) // 16 * 16
        return ( 6 * a16( fk * capv ) + 4 * a16( 12 * capv ) + a16( fk * capv ) + a16( 4 * capv ) + 3 * a16( 8 * capv )
                 + a16( fr * capc ) + 2 * a16( 4 * capc ) + a16( 32 * capc ) )
    cap = max( 4, min( int( max_vertices ), int( nb_seeds ) + 4 ) )
    return cap * ( 5 * fk + 2 * fr )


def card_nnz_capacity( nb_seeds, dim = 2 ):
    """the first guess of the laplacian's entries: a planar graph has at most `3 n - 6` edges, each in two rows ( a
    float topology may add a few slivers: the margin, and loom grows it if it was not enough ); a 3D Laguerre graph has
    15.5 neighbours per seed on average for a uniform cloud ( no bound: loom grows it past the guess )"""
    return ( 6 if int( dim ) == 2 else 18 ) * int( nb_seeds ) + 1024


class _CardLaplacian( Aggregate ):
    """the laplacian of the Laguerre graph in CSR, in RANKS ( `Laplacian2D.cuh` ): `val` are the `c_ij > 0`, `dia` the
    row sums; `nb_nnz` is written by the kernel ( capacity: `card_nnz_capacity` )"""
    row       : IntTensor[ "num_row", dict( size = 64 ) ]
    col       : IntTensor[ "num_nnz", dict( size = 64 ) ]
    val       : RealTensor[ "num_nnz" ]
    dia       : RealTensor[ "num_point" ]
    num_row   : Axis[ "nb_rows" ]
    num_nnz   : Axis[ "nb_nnz" ]
    num_point : Axis[ "nb_points" ]
    nb_rows   : ShapeVar
    nb_nnz    : ShapeVar
    nb_points : ShapeVar


class _CardMoments( Aggregate ):
    """the barycentre of each cell ( its seed if empty ) and `rho int_cell |x - p|^2`, user order"""
    bary      : RealTensor[ "num_point", "dim" ]
    cost      : RealTensor[ "num_point" ]
    num_point : Axis[ "nb_points" ]
    dim       : Axis[ "nb_dims" ]
    nb_points : ShapeVar
    nb_dims   : ShapeVar
