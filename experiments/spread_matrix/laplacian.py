"""The matrix of the Newton: `- d a / d w` for a density, from the rows sdot gives"""

import numpy
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu

from sdot.PowerDiagram import PowerDiagram


class Laplacian:
    """`M_ij = - int_{wall ij} rho / ( 2 | x_i - x_j | )`, rows of zero sum, for the diagram ( x, w ) and the density `rho`"""

    i     : numpy.ndarray    # the walls, each seen from both sides
    j     : numpy.ndarray
    coeff : numpy.ndarray    # `int_{wall ij} rho / ( 2 | x_i - x_j | )`
    gap   : numpy.ndarray    # `| x_i - x_j |`
    empty : numpy.ndarray    # the cells with no geometry

    def __init__( self, x, w, density ):
        counts, ids, vals = PowerDiagram( x, weights = w, distribution = density, kernel_dtype = "FP64" ).hessian_rows()
        ok = ( numpy.arange( ids.shape[ 1 ] )[ None, : ] < counts[ :, None ] ) & ( ids >= 0 )
        self.n = len( x )
        self.i = numpy.nonzero( ok )[ 0 ]
        self.j = ids[ ok ].astype( int )
        self.coeff = vals[ ok ].astype( float )
        self.gap = numpy.linalg.norm( x[ self.i ] - x[ self.j ], axis = 1 )
        self.diag = numpy.bincount( self.i, self.coeff, self.n )
        self.empty = self.diag <= 0

    def matrix( self, scale = 1.0 ):
        """`scale`: a factor per wall ( the same seen from both sides )"""
        c = self.coeff * scale
        off = sp.csr_matrix( ( -c, ( self.i, self.j ) ), shape = ( self.n, self.n ) )
        return sp.diags( numpy.bincount( self.i, c, self.n ) ) + 0.5 * ( off + off.T )

    def solve( self, rhs, extra = None ):
        """the solution of zero mean for this matrix plus `extra`, one seed held per connected component, as well as the cells whose row
        is nil. The rows are scaled: those of the crushed cells are tiny"""
        L = ( self.matrix() if extra is None else self.matrix() + extra ).tocsr()
        diag = L.diagonal()
        alive = numpy.nonzero( diag > 1e-14 * numpy.median( diag ) )[ 0 ]
        L = L[ alive ][ :, alive ]
        L.eliminate_zeros()
        _, comp = connected_components( L, directed = False )
        free = numpy.setdiff1d( numpy.arange( len( alive ) ), numpy.unique( comp, return_index = True )[ 1 ] )
        s = 1 / numpy.sqrt( diag[ alive[ free ] ] )
        K = sp.diags( s ) @ L[ free ][ :, free ] @ sp.diags( s )
        d = numpy.zeros( self.n )
        d[ alive[ free ] ] = s * splu( ( K + 1e-13 * sp.identity( len( free ) ) ).tocsc() ).solve( s * rhs[ alive[ free ] ] )
        return d - d.mean()

    def wall_walk( self, dw ):
        """how far the walls go when the weights change by `dw`: `( the farthest, the mean weighted by the coefficients )`"""
        s = numpy.abs( dw[ self.i ] - dw[ self.j ] ) / ( 2 * self.gap )
        return float( s.max() ), float( numpy.sqrt( ( self.coeff * s ** 2 ).sum() / self.coeff.sum() ) )
