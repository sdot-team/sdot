"""The outputs of `image-correlation.md`: the displacement of a speckled plate between two images, found by moving the nodes of a
mesh that carries diracs, so as to minimize W2 between the diracs and the second image.

    python docs/examples/image_correlation.py check          # one solve per method, without noise ( and the JAX variant )
    python docs/examples/image_correlation.py study pixels   # the noise study ( `image-correlation-pixels.json` ), and `quantized`
    python docs/examples/image_correlation.py table          # its tables, with pyxel's ( `image_correlation_pyxel.py` )
    python docs/examples/image_correlation.py pages          # the viewer pages and the picture of the gallery

The `# region` blocks are what the page shows; the rest ( the reference object, the study, the pages ) is not the point of the
example.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import sdot

OUT = Path( __file__ ).resolve().parents[ 1 ] / "public" / "examples"
PAGE = dict( compact = True, modules_from = [ "../../sviz/" ] )       # what the figures have in common: their JavaScript, `make figures-js`
N = 128                                     # pixels along each side of the images ( the unit square )
H = 1 / N                                   # the size of a pixel
CENTER = np.array( [ 0.5, 0.5 ] )
ANGLE = 6 * np.pi / 180                     # the rigid motion: a rotation around CENTER, then a translation
SHIFT = np.array( [ 5.0, -3.0 ] ) * H
NOISE_LEVELS = [ None, 1000, 100, 30 ]      # photons at the brightest pixel ( None: no noise )
ROI = np.array( [ [ 0.2, 0.28 ], [ 0.8, 0.72 ] ] )   # the region of interest, that the meshes cover ( the plate, in both states )


# ── the reference object ( not the point of the example ) ─────────────────────

def plate( X ):
    """the reference density at `X` `[ ..., 2 ]`: a speckled plate with three holes, borders smooth over about a pixel"""
    rng = np.random.default_rng( 0 )
    spots = np.stack( [ 0.2 + 0.6 * rng.random( 1500 ), 0.28 + 0.44 * rng.random( 1500 ) ], 1 )
    amps = 0.5 + rng.random( len( spots ) )
    s = np.zeros( X.shape[ :-1 ] )
    for c, a in zip( spots, amps ):
        s += a * np.exp( -( ( X - c ) ** 2 ).sum( -1 ) / ( 2 * ( 1.2 * H ) ** 2 ) )
    edge = lambda d: 0.5 * ( 1 - np.tanh( d / H ) )                    # 1 inside ( d < 0 ), 0 outside
    inside = edge( np.maximum( np.abs( X[ ..., 0 ] - 0.5 ) - 0.27, np.abs( X[ ..., 1 ] - 0.5 ) - 0.19 ) )
    for c, r in ( ( ( 0.36, 0.56 ), 0.07 ), ( ( 0.62, 0.42 ), 0.08 ), ( ( 0.66, 0.62 ), 0.04 ) ):
        inside = inside * ( 1 - edge( np.linalg.norm( X - c, axis = -1 ) - r ) )
    return inside * ( 0.2 + s )


def rotation( angle ):
    return np.array( [ [ np.cos( angle ), -np.sin( angle ) ], [ np.sin( angle ), np.cos( angle ) ] ] )


def displacement( X ):
    """the true displacement at `X` `[ ..., 2 ]`"""
    return ( X - CENTER ) @ rotation( ANGLE ).T + CENTER + SHIFT - X


def images():
    """the two images, `[ N, N ]` each, indexed `[ x, y ]`: the plate, and the plate after the rigid motion ( the same mass )"""
    c = ( np.arange( N ) + 0.5 ) * H
    x = np.stack( np.meshgrid( c, c, indexing = "ij" ), -1 )
    back = ( x - CENTER - SHIFT ) @ rotation( ANGLE ) + CENTER          # where each pixel of the second image comes from
    return plate( x ), plate( back )


def noisy( values, photons, rng ):
    """a photon count: Poisson, `photons` at the brightest pixel ( the black stays black ); `None`: the values as they are"""
    if photons is None:
        return values
    scale = photons / values.max()
    return rng.poisson( values * scale ) / scale


# region mesh
class Q1Mesh:
    """a grid of `nx` x `ny` bilinear elements over the rectangle `lo`, `hi`: the displacement of a point is the bilinear
    interpolation of the displacements of the 4 nodes of its element"""
    def __init__( self, lo, hi, nx, ny ):
        self.lo, self.hi, self.nx, self.ny = np.asarray( lo, float ), np.asarray( hi, float ), nx, ny
        ax = [ np.linspace( self.lo[ k ], self.hi[ k ], n + 1 ) for k, n in enumerate( ( nx, ny ) ) ]
        self.nodes = np.stack( np.meshgrid( *ax, indexing = "ij" ), -1 ).reshape( -1, 2 )

    def shape_functions( self, X ):
        """for each point of `X` `[ n, 2 ]`: the ids of the 4 nodes of its element, and their weights, `[ n, 4 ]` each"""
        t = ( X - self.lo ) / ( self.hi - self.lo ) * [ self.nx, self.ny ]
        e = np.clip( np.floor( t ).astype( int ), 0, [ self.nx - 1, self.ny - 1 ] )
        s = t - e
        ids, weights = [], []
        for i in ( 0, 1 ):
            for j in ( 0, 1 ):
                ids.append( ( e[ :, 0 ] + i ) * ( self.ny + 1 ) + e[ :, 1 ] + j )
                weights.append( ( s[ :, 0 ] if i else 1 - s[ :, 0 ] ) * ( s[ :, 1 ] if j else 1 - s[ :, 1 ] ) )
        return np.stack( ids, 1 ), np.stack( weights, 1 )

    def matrix( self, X ):
        """`N` `[ n, nb_nodes ]`, the same as a matrix: the displacements of the points are `N @ U`"""
        ids, weights = self.shape_functions( X )
        N = np.zeros( ( len( X ), len( self.nodes ) ) )
        np.add.at( N, ( np.arange( len( X ) )[ :, None ], ids ), weights )
        return N

    def refined( self, U ):
        """the mesh with elements twice smaller, and the displacements `U` of its nodes ( the same field )"""
        fine = Q1Mesh( self.lo, self.hi, 2 * self.nx, 2 * self.ny )
        return fine, self.matrix( fine.nodes ) @ U
# endregion mesh


def edges_of( mesh ):
    """the edges of the grid, `[ m, 2 ]` node ids"""
    ids = np.arange( len( mesh.nodes ) ).reshape( mesh.nx + 1, mesh.ny + 1 )
    return np.concatenate( [ np.stack( [ ids[ :-1, : ].ravel(), ids[ 1:, : ].ravel() ], 1 ),
                             np.stack( [ ids[ :, :-1 ].ravel(), ids[ :, 1: ].ravel() ], 1 ) ] )


# ── the diracs of the reference image ─────────────────────────────────────────

# region pixels
def pixel_diracs( f ):
    """one dirac per pixel that holds mass, at its center, of mass its value"""
    c = ( np.arange( N ) + 0.5 ) * H
    X = np.stack( np.meshgrid( c, c, indexing = "ij" ), -1 ).reshape( -1, 2 )
    keep = f.ravel() > 1e-3 * f.max()
    return X[ keep ], f.ravel()[ keep ]
# endregion pixels


# region quantized
def quantized_diracs( f, nb_diracs ):
    """`nb_diracs` diracs of equal masses that quantize the image optimally ( Lloyd ): none where it is black"""
    X = np.asarray( sdot.quantization( sdot.Image( f ), nb_diracs, seed = 0 ) )
    return X, np.full( nb_diracs, 1 / nb_diracs )
# endregion quantized


# ── three ways to find the nodal displacements ────────────────────────────────

# region direct
def direct( X, masses, g, mesh ):
    """the transport alone: each dirac goes to the barycenter of its cell, and the mesh follows these displacements as well as
    it can ( least squares weighted by the masses )"""
    b = np.asarray( solve( sdot.OtProblem( sdot.SumOfDiracs( X, weights = masses ), sdot.Image( g ) ) ).barycenters )
    N = mesh.matrix( X )
    return np.linalg.lstsq( N * np.sqrt( masses )[ :, None ], ( b - X ) * np.sqrt( masses )[ :, None ], rcond = None )[ 0 ]
# endregion direct


# region solve
def solve( pb ):
    """the transport of `pb`, from its previous solution. One that stagnates just above its tolerance ( pixels of one or two
    photons next to bright ones ) is used all the same, as `sdot.quantization` does"""
    plan = pb.solve( sdot.Iterative( on_failure = "ignore" ) )
    cost = plan.cost.detach() if hasattr( plan.cost, "detach" ) else plan.cost
    if plan.stats[ "status" ] not in ( "converged", "converged (aggregated)", "stagnation" ) or not np.isfinite( float( cost ) ):
        raise sdot.OtNotConverged( plan )
    return plan
# endregion solve


# region lloyd
def lloyd( X, masses, g, mesh, U, max_iter = 300, tol = 1e-3 * H, on_step = None, partial = False ):
    """the same step again and again: the diracs where the mesh puts them, the barycenters of their cells, and the displacement
    of the mesh that best follows them. Stops when no node moves by more than `tol`. `partial`: the diracs weigh what they hold,
    less than the image, and take the part of it that is closest ( a partial transport ). Stops too when the step grows five
    times in a row: the iteration is going away"""
    tm = None if partial else 1.0
    N = mesh.matrix( X )
    A = N.T @ ( masses[ :, None ] * N )
    pb = sdot.OtProblem( sdot.SumOfDiracs( X, weights = masses, target_mass = tm ), sdot.Image( g, target_mass = tm ) )
    last, grows = np.inf, 0
    for it in range( max_iter ):
        x = X + N @ U
        pb.source = sdot.SumOfDiracs( x, weights = masses, target_mass = tm )
        b = np.asarray( solve( pb ).barycenters )
        step = np.linalg.solve( A, N.T @ ( masses[ :, None ] * ( b - x ) ) )
        U = U + step
        if on_step:
            on_step( U )
        size = np.abs( step ).max()
        grows, last = ( grows + 1 if size > last else 0 ), size
        if size < tol or grows >= 5:
            break
    return U
# endregion lloyd


# region newton
def newton( X, masses, g, mesh, U, max_iter = 50, tol = 1e-3 * H, on_step = None ):
    """Newton on W2 with its exact Hessian. With `b` the barycenters of the cells and `M` the masses, the gradient with respect to
    the nodes is `2 N^T M ( x - b )` and the Hessian `2 N^T M N - 2 N^T M db/dU`: `db/dU` comes from PyTorch, one vector-Jacobian
    product of the barycenters per nodal unknown ( it holds the implicit derivative of the weights ). `2 N^T M N` alone is the
    Lloyd step, which always descends: it is taken instead of the Newton step when the latter does not decrease W2."""
    import torch

    N, M = torch.as_tensor( mesh.matrix( X ) ), torch.as_tensor( masses / masses.sum() )
    X = torch.as_tensor( X )
    pb = sdot.OtProblem( sdot.SumOfDiracs( X, weights = M ), sdot.Image( torch.as_tensor( g ) ) )
    lloyd_hessian = np.kron( 2 * ( N.T @ ( M[ :, None ] * N ) ).numpy(), np.eye( 2 ) )

    def at( U ):
        """W2, its gradient and its Hessian at `U`"""
        U = torch.tensor( U, requires_grad = True )
        x = X + N @ U
        pb.source = sdot.SumOfDiracs( x, weights = M )
        plan = solve( pb )
        b = plan.barycenters
        jac = np.zeros( ( U.numel(), U.numel() ) )
        for k in range( U.numel() ):                                         # row k: ( M N e_k )^T db/dU
            node, axis = divmod( k, 2 )
            cotangent = torch.zeros_like( b )
            cotangent[ :, axis ] = M * N[ :, node ]
            jac[ k ] = torch.autograd.grad( b, U, cotangent, retain_graph = True )[ 0 ].ravel().numpy()
        gradient = ( 2 * N.T @ ( M[ :, None ] * ( x - b ) ) ).detach().numpy().ravel()
        return plan.cost.item(), gradient, lloyd_hessian - 2 * ( jac + jac.T ) / 2

    cost, gradient, hessian = at( U )
    for it in range( max_iter ):
        step = -np.linalg.solve( hessian, gradient ).reshape( -1, 2 )
        new = at( U + step )
        if new[ 0 ] > cost:                                                    # the Lloyd step instead
            step = -np.linalg.solve( lloyd_hessian, gradient ).reshape( -1, 2 )
            new = at( U + step )
        U, ( cost, gradient, hessian ) = U + step, new
        if on_step:
            on_step( U )
        if np.abs( step ).max() < tol:
            break
    return U
# endregion newton


# region lbfgs
def lbfgs_torch( X, masses, g, mesh, U, max_iter = 300, on_step = None ):
    """L-BFGS on W2( the diracs carried by the mesh, the image ), the gradient by PyTorch. The unknowns are in pixels: the
    first step of L-BFGS, which is not scaled, then moves the nodes by about a pixel ( in units of the image, it would throw
    them out of it )"""
    import torch
    from scipy.optimize import minimize

    ids, weights = ( torch.as_tensor( a ) for a in mesh.shape_functions( X ) )
    X, masses = torch.as_tensor( X ), torch.as_tensor( masses )
    pb = sdot.OtProblem( sdot.SumOfDiracs( X, weights = masses ), sdot.Image( torch.as_tensor( g ) ) )

    def fun( u ):
        U = torch.tensor( u.reshape( -1, 2 ), requires_grad = True )
        pb.source = sdot.SumOfDiracs( X + H * ( weights[ :, :, None ] * U[ ids ] ).sum( 1 ), weights = masses )
        w2 = solve( pb ).cost
        w2.backward()
        return w2.item(), U.grad.numpy().ravel()

    res = minimize( fun, U.ravel() / H, jac = True, method = "L-BFGS-B", options = { "maxiter": max_iter, "ftol": 1e-15, "gtol": 1e-14 },
                    callback = on_step and ( lambda intermediate_result: on_step( H * intermediate_result.x.reshape( -1, 2 ) ) ) )
    return H * res.x.reshape( -1, 2 )
# endregion lbfgs


# region lbfgs_jax
def lbfgs_jax( X, masses, g, mesh, U, max_iter = 300, on_step = None ):
    """L-BFGS on W2( the diracs carried by the mesh, the image ), the gradient by JAX. The unknowns are in pixels"""
    import jax
    import jax.numpy as jnp
    from scipy.optimize import minimize
    jax.config.update( "jax_enable_x64", True )

    ids, weights = ( jnp.asarray( a ) for a in mesh.shape_functions( X ) )
    X, masses, g = jnp.asarray( X ), jnp.asarray( masses ), jnp.asarray( g )

    def w2( u ):
        x = X + H * ( weights[ :, :, None ] * u.reshape( -1, 2 )[ ids ] ).sum( 1 )
        return sdot.w2( sdot.SumOfDiracs( x, weights = masses ), sdot.Image( g ) )
    value_and_grad = jax.jit( jax.value_and_grad( w2 ) )

    def fun( u ):
        value, grad = value_and_grad( jnp.asarray( u ) )
        return float( value ), np.asarray( grad )

    res = minimize( fun, U.ravel() / H, jac = True, method = "L-BFGS-B", options = { "maxiter": max_iter, "ftol": 1e-15, "gtol": 1e-14 },
                    callback = on_step and ( lambda intermediate_result: on_step( H * intermediate_result.x.reshape( -1, 2 ) ) ) )
    return H * res.x.reshape( -1, 2 )
# endregion lbfgs_jax


# region coarse_to_fine
def coarse_to_fine( solver, X, masses, g, nb_levels = 3, on_step = None, on_level = None, roi = ROI, start = ( 2, 1 ), **settings ):
    """the solver on a mesh of `start` elements over the region of interest, then on meshes twice finer, each one starting from
    the displacement found on the previous one. `on_level( mesh, U )` sees the result of each mesh; `settings` go to the solver"""
    mesh = Q1Mesh( roi[ 0 ], roi[ 1 ], *start )
    U = np.zeros_like( mesh.nodes )
    for level in range( nb_levels ):
        if level:
            mesh, U = mesh.refined( U )
        U = solver( X, masses, g, mesh, U, on_step = on_step and ( lambda U, mesh = mesh: on_step( mesh, U ) ), **settings )
        if on_level:
            on_level( mesh, U )
    return mesh, U
# endregion coarse_to_fine


def meshes( X, nb_levels = 3 ):
    """the meshes of `coarse_to_fine`"""
    out = [ ]
    coarse_to_fine( lambda X, m, g, mesh, U, on_step: U, X, None, None, nb_levels, on_level = lambda mesh, U: out.append( mesh ) )
    return out


def error_px( mesh, U, truth = None, h = H ):
    """the root mean square of the error on the nodal displacements, in pixels ( of size `h` ), against `truth( X )`"""
    return float( np.sqrt( ( ( U - ( truth or displacement )( mesh.nodes ) ) ** 2 ).sum( 1 ).mean() ) / h )


def solve_direct( X, m, g, nb_levels = 3, on_level = None ):
    """the transport alone, read on each mesh of `coarse_to_fine`"""
    for mesh in meshes( X, nb_levels ):
        U = direct( X, m, g, mesh )
        if on_level:
            on_level( mesh, U )
    return mesh, U


SOLVERS = {
    "direct": solve_direct,
    "lloyd" : lambda X, m, g, nb_levels = 3, on_level = None: coarse_to_fine( lloyd, X, m, g, nb_levels, on_level = on_level ),
    "lbfgs" : lambda X, m, g, nb_levels = 3, on_level = None: coarse_to_fine( lbfgs_torch, X, m, g, nb_levels, on_level = on_level ),
    "newton": lambda X, m, g, nb_levels = 3, on_level = None: coarse_to_fine( newton, X, m, g, nb_levels, on_level = on_level ),
}


def diracs_of( kind, f ):
    if kind == "pixels":
        return pixel_diracs( f )
    return quantized_diracs( f, NB_QUANTIZED )


NB_QUANTIZED = 2000


def check():
    f, g = images()
    print( f"masses: { f.sum() * H * H :.5f} { g.sum() * H * H :.5f}" )
    for kind in ( "pixels", "quantized" ):
        X, m = diracs_of( kind, f )
        print( f"{ kind }: { len( X ) } diracs" )
        for name, solver in SOLVERS.items():
            t0 = time.perf_counter()
            mesh, U = solver( X, m, g )
            print( f"  { name :6s} error { error_px( mesh, U ) :.4f} px  { time.perf_counter() - t0 :.1f}s" )
    X, m = pixel_diracs( f )
    t0 = time.perf_counter()
    mesh, U = coarse_to_fine( lbfgs_jax, X, m, g )
    print( f"  lbfgs ( jax ) error { error_px( mesh, U ) :.4f} px  { time.perf_counter() - t0 :.1f}s" )


def study( kind, nb_seeds = 8 ):
    """every method, the diracs of `kind`, every noise level, `nb_seeds` draws of the noise: the nodal errors"""
    f0, g0 = images()
    path = OUT / f"image-correlation-{ kind }.json"
    rows = json.loads( path.read_text() ) if path.exists() else []
    done = { ( r[ "kind" ], r[ "method" ], r[ "photons" ], r[ "seed" ] ) for r in rows }
    for photons in NOISE_LEVELS:
        for seed in range( nb_seeds if photons else 1 ):
            rng = np.random.default_rng( 1000 + seed )
            f, g = noisy( f0, photons, rng ), noisy( g0, photons, rng )
            for kind in ( kind, ):
                X = m = None
                for name, solver in SOLVERS.items():
                    if ( kind, name, photons, seed ) in done:
                        continue
                    if X is None:
                        X, m = diracs_of( kind, f )
                    t0 = time.perf_counter()
                    levels = [ ]
                    try:
                        mesh, U = solver( X, m, g, on_level = lambda mesh, U: levels.append( error_px( mesh, U ) ) )
                        failure = None
                    except Exception as e:
                        failure = f"{ type( e ).__name__ }: { str( e )[ :200 ] }"
                        print( f"photons { photons } seed { seed } { kind :9s} { name :6s} FAILED { failure }", flush = True )
                    rows.append( dict( kind = kind, method = name, photons = photons, seed = seed, levels = levels, failure = failure,
                                       nb_diracs = len( X ), time = time.perf_counter() - t0 ) )
                    if failure:
                        path.write_text( json.dumps( rows ) )
                        continue
                    print( f"photons { photons } seed { seed } { kind :9s} { name :6s} error by level " + " ".join( f"{ e :.4f}" for e in levels ) +
                           f" px  { rows[ -1 ][ 'time' ] :.1f}s", flush = True )
                    path.write_text( json.dumps( rows ) )


def table():
    """the root mean square of the nodal errors over the draws, in pixels, for each mesh ( 2 x 1, 4 x 2, 8 x 4 ), from the files of
    `study` and of `image_correlation_pyxel.py`"""
    rows = [ ]
    for name in ( "pixels", "quantized", "pyxel" ):
        if ( OUT / f"image-correlation-{ name }.json" ).exists():
            rows += json.loads( ( OUT / f"image-correlation-{ name }.json" ).read_text() )
    for kind, methods in ( ( "image", [ "pyxel" ] ), ( "pixels", list( SOLVERS ) ), ( "quantized", list( SOLVERS ) ) ):
        print( f"\n{ kind }\n| photons | " + " | ".join( f"{ name } { k }" for name in methods for k in ( "2x1", "4x2", "8x4" ) ) + " |" )
        for photons in NOISE_LEVELS:
            cells = []
            for name in methods:
                sel = [ r for r in rows if r[ "kind" ] == kind and r[ "method" ] == name and r[ "photons" ] == photons ]
                e = np.array( [ r[ "levels" ] for r in sel if not r.get( "failure" ) ] )
                nb_failed = sum( bool( r.get( "failure" ) ) for r in sel )
                cells += [ f"{ v :.3f}" for v in np.sqrt( np.mean( e ** 2, axis = 0 ) ) ] if len( e ) else [ "" ] * 3
                if nb_failed:
                    cells[ -1 ] += f" ( { nb_failed } failed )"
            print( f"| { photons or '∞' } | " + " | ".join( cells ) + " |" )


PAGE_PHOTONS = 100       # the noise of the pages


def page_images():
    """the two images of the pages, with their noise"""
    rng = np.random.default_rng( 1000 )
    return [ noisy( image, PAGE_PHOTONS, rng ) for image in images() ]


def write_page( kind ):
    """Newton, coarse to fine, on the images of the pages, and its page"""
    f, g = page_images()
    X, m = diracs_of( kind, f )
    history = [ ]
    mesh, U = coarse_to_fine( newton, X, m, g, on_step = lambda mesh, U: history.append( ( mesh, U.copy() ) ) )
    print( f"{ kind }: { len( history ) } iterations, error { error_px( mesh, U ) :.3f} px" )
    draw_page( kind, f, g, X, history )
    return f, g, X, m, mesh, U


def draw_page( kind, f, g, X, history ):
    """the second image ( noisy ) under the mesh and its diracs, at each iteration ( `history`: mesh and displacements ); the first
    image and the true position of the mesh in layers of their own"""
    viz = sdot.Visualizer( title = f"Image correlation ( { kind } )", frame_axis = "iteration" )
    viz.add_layer( "first image", visible = False )
    viz.add_layer( "true mesh", visible = False )
    viz.add_image( f, [ 0, 0 ], [ 1, 1 ], layer = "first image" )
    viz.add_image( g, [ 0, 0 ], [ 1, 1 ], layer = "second image" )
    errors = [ ]
    for it, ( mesh, U ) in enumerate( [ ( history[ 0 ][ 0 ], np.zeros_like( history[ 0 ][ 1 ] ) ) ] + history ):
        if it:
            viz.new_frame( it )
        ids, weights = mesh.shape_functions( X )
        viz.add_points( X + ( weights[ :, :, None ] * U[ ids ] ).sum( 1 ), color = "#ff7f0e", layer = "diracs" )
        viz.add_edges( mesh.nodes + U, edges_of( mesh ), color = "#1f77b4", layer = "mesh" )
        viz.add_edges( mesh.nodes + displacement( mesh.nodes ), edges_of( mesh ), color = "#2ca02c", layer = "true mesh" )
        errors.append( error_px( mesh, U ) )
    viz.add_curve( "nodal error ( px )", errors, log_y = True )
    viz.write_view( OUT / f"image-correlation-{ kind }.view", **PAGE )


def write_png( g, X, mesh, U ):
    """the picture of the gallery: the second image, the mesh and its diracs at the end"""
    import matplotlib
    matplotlib.use( "Agg" )
    import matplotlib.pyplot as plt
    fig = plt.figure( figsize = ( 8, 6 ) )
    ax = fig.add_axes( ( 0, 0, 1, 1 ) )
    ax.imshow( g.T, origin = "lower", extent = ( 0, 1, 0, 1 ), cmap = "gray" )
    ids, weights = mesh.shape_functions( X )
    x = X + ( weights[ :, :, None ] * U[ ids ] ).sum( 1 )
    ax.scatter( x[ :, 0 ], x[ :, 1 ], s = 3, color = "#ff7f0e", linewidths = 0 )
    p = mesh.nodes + U
    for a, b in edges_of( mesh ):
        ax.plot( p[ [ a, b ], 0 ], p[ [ a, b ], 1 ], color = "#1f77b4", linewidth = 1.5 )
    ax.set_xlim( 0.5 - 0.4, 0.5 + 0.4 ); ax.set_ylim( 0.5 - 0.3, 0.5 + 0.3 )
    ax.axis( "off" )
    fig.savefig( OUT / "img" / "image-correlation.png", dpi = 100, transparent = True )
    plt.close( fig )


# ── a real speckle, seen through a window ( partial transport ) ───────────────

SPECKLE = Path( __file__ ).resolve().parent / "data" / "speckle.png"
SPECKLE_BIN = 3                                         # pixels of the photo averaged into one pixel of the images
SPECKLE_N = 720 // SPECKLE_BIN                          # pixels along each side of the images
SPECKLE_ROI = np.array( [ [ 0.15, 0.15 ], [ 0.85, 0.85 ] ] )
SPECKLE_BAND = 16                                       # the guard band, in pixels
SPECKLE_METHOD = "lloyd, mesh over the band"            # ( the rows of the study )
SPECKLE_ANGLE = 1 * np.pi / 180                         # a small rigid motion: at most 4.6 pixels in the window
SPECKLE_SHIFT = np.array( [ 2.5, -1.5 ] ) / SPECKLE_N


def speckle_displacement( X ):
    """the true displacement of the speckle at `X` `[ ..., 2 ]`"""
    return ( X - CENTER ) @ rotation( SPECKLE_ANGLE ).T + CENTER + SPECKLE_SHIFT - X


def speckle_images():
    """the photo of a speckle ( 720 x 720 of its pixels, away from the scale bar ) is the object, its gray level the mass. Each
    image averages blocks of `SPECKLE_BIN`^2 pixels of the photo ( what a pixel of the camera integrates ), the second one after
    the rigid motion ( a cubic spline of the photo ). `f, g`, `[ SPECKLE_N, SPECKLE_N ]` each, indexed `[ x, y ]`"""
    from PIL import Image as PILImage
    from scipy import ndimage
    photo = np.asarray( PILImage.open( SPECKLE ).convert( "L" ), dtype = float ) / 255
    photo = np.ascontiguousarray( photo[ :720, 66:786 ].T[ :, ::-1 ] )
    m = len( photo )
    t = ( np.arange( m ) + 0.5 ) / m
    x = np.stack( np.meshgrid( t, t, indexing = "ij" ), -1 )
    back = ( x - CENTER - SPECKLE_SHIFT ) @ rotation( SPECKLE_ANGLE ) + CENTER
    moved = ndimage.map_coordinates( ndimage.spline_filter( photo, order = 3, mode = "reflect" ), [ back[ ..., 0 ] * m - 0.5, back[ ..., 1 ] * m - 0.5 ],
                                     order = 3, prefilter = False, mode = "reflect" )
    block = lambda a: a.reshape( SPECKLE_N, SPECKLE_BIN, SPECKLE_N, SPECKLE_BIN ).mean( ( 1, 3 ) )
    return block( photo ), np.clip( block( moved ), 0, None )


# region window
def window_diracs( f, roi, band ):
    """one dirac per pixel of the region of interest `roi` grown by a band of `band` pixels, of mass its value; and that grown
    region"""
    n = len( f )
    c = ( np.arange( n ) + 0.5 ) / n
    X = np.stack( np.meshgrid( c, c, indexing = "ij" ), -1 ).reshape( -1, 2 )
    masses = f.ravel() / n ** 2
    grown = roi + np.array( [ [ -1 ], [ 1 ] ] ) * band / n
    keep = ( ( X >= grown[ 0 ] ) & ( X <= grown[ 1 ] ) ).all( 1 ) & ( masses > 0 )
    return X[ keep ], masses[ keep ], grown
# endregion window


# region speckle_solve
def speckle_solve( f, g, band = SPECKLE_BAND, on_step = None, on_level = None ):
    """the displacement of the window of the speckle: Lloyd on meshes of 2 x 2, 4 x 4 and 8 x 8 elements over the region of
    interest grown by the guard band, the diracs ( lighter than the image ) taking the closest part of it"""
    X, masses, grown = window_diracs( f, SPECKLE_ROI, band )
    return coarse_to_fine( lloyd, X, masses, g, roi = grown, start = ( 2, 2 ), partial = True, tol = 1e-3 / SPECKLE_N,
                           on_step = on_step, on_level = on_level )


def speckle_error( mesh, U ):
    """the root mean square of the error, in pixels, at the nodes of the mesh of the same size over the region of interest ( the
    mesh of `speckle_solve` may cover the guard band too )"""
    nodes = Q1Mesh( SPECKLE_ROI[ 0 ], SPECKLE_ROI[ 1 ], mesh.nx, mesh.ny ).nodes
    u = mesh.matrix( nodes ) @ U
    return float( np.sqrt( ( ( u - speckle_displacement( nodes ) ) ** 2 ).sum( 1 ).mean() ) * SPECKLE_N )
# endregion speckle_solve


def speckle_study( nb_seeds = 8 ):
    """without and with the guard band, every noise level, `nb_seeds` draws: the nodal errors ( `image-correlation-speckle.json` )"""
    f0, g0 = speckle_images()
    path = OUT / "image-correlation-speckle.json"
    rows = json.loads( path.read_text() ) if path.exists() else []
    done = { ( r[ "kind" ], r[ "photons" ], r[ "seed" ] ) for r in rows }
    for photons in NOISE_LEVELS:
        for seed in range( nb_seeds if photons else 1 ):
            rng = np.random.default_rng( 1000 + seed )
            f, g = noisy( f0, photons, rng ), noisy( g0, photons, rng )
            for band in ( 0, SPECKLE_BAND ):
                kind = f"band { band }"
                if ( kind, photons, seed ) in done:
                    continue
                t0 = time.perf_counter()
                levels = [ ]
                speckle_solve( f, g, band, on_level = lambda mesh, U: levels.append( speckle_error( mesh, U ) ) )
                rows.append( dict( kind = kind, method = SPECKLE_METHOD, photons = photons, seed = seed, levels = levels, failure = None,
                                   time = time.perf_counter() - t0 ) )
                print( f"photons { photons } seed { seed } { kind } error by level " + " ".join( f"{ e :.4f}" for e in levels ) +
                       f" px  { rows[ -1 ][ 'time' ] :.1f}s", flush = True )
                path.write_text( json.dumps( rows ) )


def speckle_table():
    """the root mean square of the nodal errors over the draws, in pixels, on the 2 x 2, 4 x 4 and 8 x 8 meshes, with pyxel's"""
    rows = [ ]
    for name in ( "speckle", "speckle-pyxel" ):
        if ( OUT / f"image-correlation-{ name }.json" ).exists():
            rows += json.loads( ( OUT / f"image-correlation-{ name }.json" ).read_text() )
    kinds = [ "band 0", f"band { SPECKLE_BAND }", "image" ]                  # ( "image": pyxel's rows )
    print( "| photons | partial transport | with the guard band | pyxel |" )
    for photons in NOISE_LEVELS:
        cells = [ ]
        for kind in kinds:
            e = np.array( [ r[ "levels" ] for r in rows if r[ "kind" ] == kind and r[ "photons" ] == photons and not r.get( "failure" ) ] )
            cells.append( " / ".join( f"{ v :.4f}" for v in np.sqrt( np.mean( e ** 2, axis = 0 ) ) ) if len( e ) else "" )
        print( f"| { photons or '∞' } | " + " | ".join( cells ) + " |" )


def write_speckle_page( photons = 1000, nb_frames = 30 ):
    """the second image ( noisy ), the region of interest, the mesh and the diracs ( one in 4: they are many ) at the iterations of
    Lloyd, coarse to fine ( at most `nb_frames` of them ); the first image and the true mesh in layers"""
    rng = np.random.default_rng( 1000 )
    f0, g0 = speckle_images()
    f, g = noisy( f0, photons, rng ), noisy( g0, photons, rng )
    X, masses, grown = window_diracs( f, SPECKLE_ROI, SPECKLE_BAND )
    history = [ ]
    mesh, U = speckle_solve( f, g, on_step = lambda mesh, U: history.append( ( mesh, U.copy() ) ) )
    print( f"speckle: { len( history ) } iterations, error { speckle_error( mesh, U ) :.4f} px" )
    kept = np.unique( np.geomspace( 1, len( history ), nb_frames ).astype( int ) - 1 )
    frames = [ ( history[ 0 ][ 0 ], 0 * history[ 0 ][ 1 ] ) ] + [ history[ k ] for k in kept ]
    shown = np.arange( len( X ) ) % 4 == 0
    viz = sdot.Visualizer( title = "Image correlation ( speckle )", frame_axis = "iteration" )
    viz.add_layer( "first image", visible = False )
    viz.add_layer( "true mesh", visible = False )
    viz.add_image( f, [ 0, 0 ], [ 1, 1 ], layer = "first image" )
    viz.add_image( g, [ 0, 0 ], [ 1, 1 ], layer = "second image" )
    lo, hi = SPECKLE_ROI
    viz.add_edges( np.array( [ lo, [ hi[ 0 ], lo[ 1 ] ], hi, [ lo[ 0 ], hi[ 1 ] ] ] ), closed = True, color = "#d62728", shared = True, layer = "region" )
    errors = [ ]
    for k, ( mesh, U ) in enumerate( frames ):
        if k:
            viz.new_frame( k )
        ids, weights = mesh.shape_functions( X[ shown ] )
        x = X[ shown ] + ( weights[ :, :, None ] * U[ ids ] ).sum( 1 )
        band = ~( ( X[ shown ] >= SPECKLE_ROI[ 0 ] ) & ( X[ shown ] <= SPECKLE_ROI[ 1 ] ) ).all( 1 )
        viz.add_points( x[ ~band ], color = "#ff7f0e", layer = "diracs" )
        viz.add_points( x[ band ], color = "#9467bd", layer = "diracs of the band" )
        viz.add_edges( mesh.nodes + U, edges_of( mesh ), color = "#1f77b4", layer = "mesh" )
        viz.add_edges( mesh.nodes + speckle_displacement( mesh.nodes ), edges_of( mesh ), color = "#2ca02c", layer = "true mesh" )
        errors.append( speckle_error( mesh, U ) )
    viz.add_curve( "nodal error ( px )", errors, log_y = True )
    viz.write_view( OUT / "image-correlation-speckle.view", **PAGE )


if __name__ == "__main__":
    what = sys.argv[ 1 ] if len( sys.argv ) > 1 else "check"
    if what == "check":
        check()
    elif what == "study":
        study( sys.argv[ 2 ], int( sys.argv[ 3 ] ) if len( sys.argv ) > 3 else 8 )
    elif what == "pages":
        write_page( "quantized" )
        f, g, X, m, mesh, U = write_page( "pixels" )
        write_png( g, X, mesh, U )
    elif what == "speckle-study":
        speckle_study( int( sys.argv[ 2 ] ) if len( sys.argv ) > 2 else 8 )
    elif what == "speckle-table":
        speckle_table()
    elif what == "speckle-page":
        write_speckle_page()
    elif what == "table":
        table()
