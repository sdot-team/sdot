"""THE SOLUTION of a 1D transport solved by its cell bounds ( `sdot/ot1d/bounds_1d.h` ): what the sort of `SdotPlan1d` does not
take -- the PARTIAL transport ( a source lighter than the target, the rest of the target to a sink ) and the densities without a
cumulative table ( `SumOfGaussians` ).

It is requested from an `OtProblem` in 1D, which picks it by itself:

    OtProblem( SumOfDiracs( x, target_mass = 0.5 ), Box() ).solve()       # partial: half of the box is transported
    OtProblem( SumOfDiracs( x ), SumOfGaussians( c, s ) ).solve()          # gaussians

The cells are intervals. Balanced, they tile the support in the order of the diracs ( the inversion of the cumulative mass ).
Partial, each is the power cell capped by the ball `| y - x_i | <= sqrt( w_i )`, and the diracs gather in clusters of touching
cells separated by gaps that go to the sink -- an isotonic problem in 1D, solved exactly by thresholds ( see the C++ ).

The density is read as affine pieces ( an `Image` of degree 0 or 1, a `Box` ) plus isotropic gaussians ( integrated on their
declared support, `support_sigmas` or `support_box`: the mass beyond is lost, as in 2D and 3D ).

= The derivatives

The solve runs on DETACHED inputs ( one `loom.ffi_call`, no adjoint ). The cost is then the DUAL at the fitted weights,
whose derivative is that of the cost by the envelope theorem, written as its first order around the inputs:

    cost = cost( inputs ) + sum_i g_x_i ( x_i - x_i' ) + sum_i w_i ( m_i - m_i' ) + sum_theta g_theta ( theta - theta' )

`'` the detached values, `g_x_i = 2 m_i ( x_i - b_i )` ( `b_i` the barycenter ), `w_i` the weight of the dirac ( the derivative
with respect to its mass ), `g_theta = int psi d rho / d theta` for the pixel values ( or the Bernstein coefficients ) of an image
and the masses, centres and deviations of the gaussians, `psi = ( y - x_i )^2 - w_i` on the cell of `i`, 0 in the sink. The
barycenters, the weights and the masses of the cells are not differentiable ( as in `SdotPlan1d` ).
"""
import numpy as np

import loom
from loom.compilation.FfiCode import FfiCode
from loom.tensor import Axis, RealTensor, ShapeVar, Tensor

_STATS = ( "cost", "status", "nb_splits", "residual" )


class SdotPlan1dCells:
    """The plan of a 1D transport solved by its cell bounds: partial transport, gaussians. `cost`, `barycenters` ( `[ n, 1 ]` ),
    `cell_masses`, `weights` ( the potentials of the diracs: `psi = ( y - x_i )^2 - w_i` on their cells ), `cell_bounds`
    ( `[ n, 2 ]` ), `stats`. See the module docstring."""

    def __init__( self, src_dist, dst_dist, partial = False, tol = 1e-10 ):
        src = src_dist.normalized_version( nb_dims = 1 )
        dst = dst_dist.normalized_version( nb_dims = 1 )
        if getattr( dst, "_is_dirac_source", False ):
            src, dst = dst, src
        if not getattr( src, "_is_dirac_source", False ) or not hasattr( src, "positions" ):
            raise NotImplementedError( "the 1D transport by cell bounds takes diracs with positions ( `SumOfDiracs` ) against a density" )
        if src.batch_axes or getattr( dst, "batch_axes", None ):
            raise NotImplementedError( "the 1D transport by cell bounds ( partial, gaussians ): one transport at a time for now, not a batch" )
        if getattr( loom.resolved_device(), "is_cuda_gpu", False ):
            raise NotImplementedError( "the 1D transport by cell bounds ( partial, gaussians ): on the CPU for now ( `LOOM_DEVICE=cpu` )" )
        self.partial = bool( partial )

        x_live = src.positions.raw
        ops = loom.ops( x_live )
        x_live = ops.reshape( x_live, ( -1, ) )
        m_live = ops.reshape( src.weights.raw, ( -1, ) )
        n = int( x_live.shape[ 0 ] )
        dens = _density_1d( dst )

        sg = ops.stop_gradient
        num_x = Axis( ShapeVar( n ), name = "num_dirac_1d" )
        K, G = dens[ "K" ], dens[ "G" ]
        num_e = Axis( ShapeVar( max( K, 1 ) + 1 ), name = "num_edge_1d" )
        num_k = Axis( ShapeVar( max( K, 1 ) ), name = "num_piece_1d" )
        num_g = Axis( ShapeVar( max( G, 1 ) ), name = "num_gaussian_1d" )
        num_p = Axis( ShapeVar( 6 ), name = "num_prm_1d" )
        num_s = Axis( ShapeVar( len( _STATS ) ), name = "num_stat_1d" )

        def det( v, axis ):
            return RealTensor[ axis ]( sg( v ) )

        outs = dict( w = RealTensor[ num_x ](), a = RealTensor[ num_x ](), b = RealTensor[ num_x ](), mass = RealTensor[ num_x ](),
                     bary = RealTensor[ num_x ](), gx = RealTensor[ num_x ](), gL = RealTensor[ num_k ](), gR = RealTensor[ num_k ](),
                     gW = RealTensor[ num_g ](), gc = RealTensor[ num_g ](), gs = RealTensor[ num_g ](), stats = RealTensor[ num_s ]() )
        prm = np.array( [ K, G, dens[ "lo" ], dens[ "hi" ], 1.0 if self.partial else 0.0, float( tol ) ] )
        names = ( "x", "m", "e", "L", "R", "c", "s", "W", "prm" ) + tuple( outs )
        loom.ffi_call(
            "sdot_plan_1d_cells",
            FfiCode.inline( "sdot::ot1d::bounds_1d_ffi( " + ", ".join(
                                [ f"args.inputs.{ k }" for k in names[ :9 ] ] + [ f"args.outputs.{ k }" for k in names[ 9: ] ] ) + " );",
                            includes = [ "sdot/ot1d/bounds_1d_ffi.h" ] ),
            x = det( x_live, num_x ), m = det( m_live, num_x ),
            e = det( dens[ "e" ], num_e ), L = det( dens[ "L" ], num_k ), R = det( dens[ "R" ], num_k ),
            c = det( dens[ "c" ], num_g ), s = det( dens[ "s" ], num_g ), W = det( dens[ "W" ], num_g ),
            prm = RealTensor[ num_p ]( prm ),
            has_dynamic_capacity = False,
            **{ k: loom.out( v ) for k, v in outs.items() },
        )
        raw = { k: v.raw for k, v in outs.items() }
        st = raw[ "stats" ]

        # the cost, with its first order around the detached inputs ( see the module docstring )
        cost = st[ 0 ] + ops.sum( raw[ "gx" ] * ( x_live - sg( x_live ) ) ) + ops.sum( raw[ "w" ] * ( m_live - sg( m_live ) ) )
        cost = cost + dens[ "first_order" ]( raw, sg )
        self.cost = Tensor.as_tensor( cost )
        self.barycenters = Tensor.as_tensor( ops.reshape( raw[ "bary" ], ( n, 1 ) ) )
        self.cell_masses = Tensor.as_tensor( raw[ "mass" ] )
        self.weights = Tensor.as_tensor( raw[ "w" ] )
        self.cell_bounds = Tensor.as_tensor( ops.stack( [ raw[ "a" ], raw[ "b" ] ], axis = 1 ) )
        self.stats = { "solver": "1d cells ( partial )" if self.partial else "1d cells", "stats_raw": st }
        if not loom.is_traced( st ):
            from loom.tensor.host import to_host
            h = np.asarray( to_host( st ), dtype = float )
            self.stats.update( status = "converged" if h[ 1 ] == 0 else "masses off", nb_splits = int( h[ 2 ] ), residual = float( h[ 3 ] ) )

    @classmethod
    def _solve( cls, problem, settings, verbose = False, partial = False ):
        """`OtProblem.solve()` in 1D, when the sort does not take the problem ( see `OtProblem.solve` )"""
        plan = cls( problem.source, problem.target, partial = partial )
        if verbose:
            print( f"  1D transport by cell bounds ( { 'partial' if partial else 'balanced' } ): { plan.stats }" )
        return plan


def _density_1d( dst ):
    """the density as `Density1d` reads it ( `sdot/ot1d/Density1d.h` ): `K` affine pieces ( edges `e`, end values `L`, `R` ), `G`
    gaussians ( `c`, `s`, `W` ) on `[ lo, hi ]`, as framework arrays ( padded to one entry ), and `first_order( raw, sg )`: the
    cotangents of the call ( `raw` ) times the live parameters minus their detached values"""
    from .distributions.Image import Image
    from .distributions.SumOfGaussians import SumOfGaussians
    from loom.tensor.host import to_host
    if isinstance( dst, SumOfGaussians ):
        c = dst.positions.raw
        ops = loom.ops( c )
        c = ops.reshape( c, ( -1, ) )
        s = ops.reshape( dst.sigmas.raw, ( -1, ) )
        W = ops.reshape( dst.weights.raw, ( -1, ) )
        if len( s.shape ) != 1 or s.shape[ 0 ] != c.shape[ 0 ]:
            raise NotImplementedError( "SumOfGaussians in 1D: one deviation per gaussian" )
        hs = dst.bounding_half_spaces()
        lo, hi = -np.inf, np.inf
        if hs is not None:
            dirs, offs = hs
            try:
                offs = np.asarray( offs if isinstance( offs, np.ndarray ) else to_host( ops.stop_gradient( offs ) ), dtype = float ).reshape( -1 )
            except Exception:
                raise NotImplementedError( "SumOfGaussians in 1D under a trace: give `support_box`, or `support_sigmas = None`" )
            dirs = np.asarray( dirs, dtype = float ).reshape( -1 )
            for dv, o in zip( dirs, offs ):
                if dv > 0: hi = min( hi, o / dv )
                else:      lo = max( lo, o / dv )
        z = np.zeros( 1 )
        def first_order( raw, sg ):
            return sum( ops.sum( raw[ g ] * ( v - sg( v ) ) ) for g, v in ( ( "gc", c ), ( "gs", s ), ( "gW", W ) ) )
        return dict( K = 0, G = int( c.shape[ 0 ] ), e = np.array( [ 0.0, 1.0 ] ), L = z, R = z, c = c, s = s, W = W, lo = lo, hi = hi,
                     first_order = first_order )
    if isinstance( dst, Image ):
        if dst.is_polynomial and dst.degree > 1:
            raise NotImplementedError( "Image in 1D: pixels of degree 0 or 1 ( a higher degree goes through a power diagram in 2D or 3D )" )
        poly = dst.is_polynomial
        live = dst.coeffs.raw if poly else dst.values.raw
        ops = loom.ops( live )
        live = ops.reshape( live, ( -1, 2 ) if poly else ( -1, ) )
        L, R = ( live[ :, 0 ], live[ :, 1 ] ) if poly else ( live, live )
        K = int( L.shape[ 0 ] )
        # the edges of the pixels, in physical coordinates ( constants of the transport: detached )
        sg = ops.stop_gradient
        knots = sg( ops.reshape( dst.knots.raw, ( -1, ) ) )[ : K + 1 ] if dst.knots.is_defined else np.arange( K + 1, dtype = float )
        f = sg( ops.reshape( dst.frame.raw, ( -1, ) ) )[ 0 ] if dst.frame.is_defined else 1.0
        o = sg( ops.reshape( dst.origin.raw, ( -1, ) ) )[ 0 ] if dst.origin.is_defined else 0.0
        e = o + f * knots
        try:
            flip = float( np.asarray( to_host( f ) ) ) < 0
        except Exception:
            flip = False                                 # ( a traced frame: taken as direct )
        rev = lambda a: a[ np.arange( int( a.shape[ 0 ] ) - 1, -1, -1 ) ]
        if flip:                                         # ( the pixels from right to left: their ends swap )
            e, L, R = rev( e ), rev( R ), rev( L )

        def first_order( raw, sg ):
            gL, gR = raw[ "gL" ], raw[ "gR" ]
            if flip:
                gL, gR = rev( gR ), rev( gL )
            if poly:
                return ops.sum( gL * ( live[ :, 0 ] - sg( live[ :, 0 ] ) ) ) + ops.sum( gR * ( live[ :, 1 ] - sg( live[ :, 1 ] ) ) )
            return ops.sum( ( gL + gR ) * ( live - sg( live ) ) )
        return dict( K = K, G = 0, e = e, L = L, R = R, c = np.zeros( 1 ), s = np.ones( 1 ), W = np.zeros( 1 ), lo = -np.inf, hi = np.inf,
                     first_order = first_order )
    raise NotImplementedError( f"the 1D transport by cell bounds ( partial, gaussians ): a density made of pieces ( `Image`, `Box` ) or "
                               f"gaussians, not { type( dst ).__name__ }" )
