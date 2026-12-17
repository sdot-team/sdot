"""The quantization energy F( x ) of `n` diracs on a torus, in two variants, and its exact Hessian.

    equal masses    F( x ) = max_psi Phi( x, psi ) = W2^2( diracs of mass 1, Lebesgue )
    free masses     F( x ) = Phi( x, 0 ), the Voronoi energy ( the masses are optimal too )

    Phi( x, psi ) = int min_i c_i( y ) dy + sum_i psi_i,    c_i( y ) = |y - x_i|^2 - psi_i

The second variation of Phi has a closed form, a sum over the edges e_ij of the diagram, at distance d_ij of seeds:

    d2 Phi = sum_i 2 m_i |dx_i|^2 - sum_ij int_{e_ij} ( dc_i - dc_j )^2 / ( 2 d_ij )

Hence F'' <= 2 m: Lloyd's step is 1 / L, and a mode of eigenvalue `2 r` ( r in [ 0, 1 ] ) loses a fraction r per Lloyd step."""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from .diagram import power_diagram

HEXAGON = 5 / ( 18 * np.sqrt( 3 ) )      # int |y|^2 over the regular hexagon of area 1
GAUSS = ( 0.5 - 0.5 / np.sqrt( 3 ), 0.5 + 0.5 / np.sqrt( 3 ) )      # exact for the quadratics on an edge


class Energy:
    """`evaluate( x )` gives F and its gradient, `hessian( )` the Hessian at the last evaluated `x`"""
    def __init__( self, box, equal_masses = True, mass_tol = 1e-10 ):
        self.box, self.equal_masses, self.mass_tol = np.asarray( box, float ), equal_masses, mass_tol
        self.psi = self.diagram = None
        self.nb_diagrams = 0

    def evaluate( self, x ):
        if self.equal_masses:
            self._solve_weights( x )
        else:
            self._cut( x, np.zeros( len( x ) ) )
        d = self.diagram
        return d.second.sum() + self.psi @ ( 1 - d.mass ), -2 * d.first

    def hessian( self ):
        """dense [ 2 n, 2 n ]"""
        n = len( self.psi )
        full = self._second_variation()
        xx = full[ :2 * n, :2 * n ].toarray()
        if not self.equal_masses:
            return xx
        # psi is eliminated; it is defined up to a constant: psi_0 = 0
        xp, pp = full[ :2 * n, 2 * n + 1: ].tocsc(), full[ 2 * n + 1:, 2 * n + 1: ].tocsc()
        res = xx - xp @ splu( pp ).solve( xp.T.toarray() )
        return ( res + res.T ) / 2

    # ── the weights of the equal masses ──────────────────────────────────────

    def _solve_weights( self, x ):
        """damped Newton on psi, from the previous weights when they leave no cell empty"""
        warm = self.psi is not None and len( self.psi ) == len( x )
        self._cut( x, self.psi if warm else np.zeros( len( x ) ) )
        if warm and self.diagram.mass.min() < 0.1:
            self._cut( x, np.zeros( len( x ) ) )
        floor = min( 0.5, self.diagram.mass.min() / 2 )
        for _ in range( 200 ):
            psi, err = self.psi, 1 - self.diagram.mass
            norm = np.linalg.norm( err )
            if np.abs( err ).max() < self.mass_tol:
                return
            step = np.zeros( len( x ) )
            step[ 1: ] = splu( self._mass_laplacian()[ 1:, 1: ].tocsc() ).solve( err[ 1: ] )
            t = 1.0
            while True:
                self._cut( x, psi + t * step )
                if self.diagram.mass.min() > floor and np.linalg.norm( 1 - self.diagram.mass ) <= ( 1 - t / 2 ) * norm:
                    break
                t /= 2
                if t < 1e-8:
                    if norm < 1e-7:
                        return
                    raise RuntimeError( f"the transport does not converge ( error { norm :.2e} )" )
        raise RuntimeError( "the transport does not converge" )

    def _cut( self, x, psi ):
        self.psi, self.diagram = psi, power_diagram( x, psi, self.box )
        self.nb_diagrams += 1

    def _mass_laplacian( self ):
        d, n = self.diagram, len( self.psi )
        w = d.length / ( 2 * d.dist )
        return sp.diags( np.bincount( d.i, w, n ) ) - sp.csr_matrix( ( w, ( d.i, d.j ) ), ( n, n ) )

    # ── the second variation ─────────────────────────────────────────────────

    def _second_variation( self ):
        """sparse [ 3 n, 3 n ], unknowns ( x_0, y_0, x_1, ..., psi_0, psi_1, ... )"""
        d, n = self.diagram, len( self.psi )
        cols = np.stack( [ 2 * d.i, 2 * d.i + 1, 2 * d.j, 2 * d.j + 1, 2 * n + d.i, 2 * n + d.j ], 1 )
        blocks = 0
        for g in GAUSS:
            y = d.p + g * ( d.q - d.p )                        # from x_i
            z = y - d.delta                                    # from x_j
            one = np.ones( len( y ) )
            v = np.stack( [ -2 * y[ :, 0 ], -2 * y[ :, 1 ], 2 * z[ :, 0 ], 2 * z[ :, 1 ], -one, one ], 1 )
            # 1/2 of the length per Gauss point, 1/2 because each edge is there from both sides
            blocks = blocks - ( d.length / ( 8 * d.dist ) )[ :, None, None ] * v[ :, :, None ] * v[ :, None, : ]
        rows = np.repeat( cols, 6, 1 ).ravel()
        edges = sp.csr_matrix( ( blocks.ravel(), ( rows, np.tile( cols, 6 ).ravel() ) ), ( 3 * n, 3 * n ) )
        return ( edges + sp.diags( np.concatenate( [ np.repeat( 2 * d.mass, 2 ), np.zeros( n ) ] ) ) ).tocsr()
