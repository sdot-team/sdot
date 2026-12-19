"""The exact targets, each able to give a spread version of itself on a grid of the unit square"""

from functools import lru_cache

import numpy
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

import loom
from sdot import Image
from sdot.PowerDiagram import PowerDiagram


def image( values ):
    """a piecewise constant density of mass 1 on the unit square"""
    return loom.stop_gradient( sdot_image( values )._loom_obj )      # ( what `PowerDiagram` takes as a density )


def sdot_image( values ):
    return Image( values = numpy.ascontiguousarray( values / values.mean() ), origin = [ 0.0, 0.0 ], pixel_frame = numpy.eye( 2 ) / len( values ) )


def masses_of( density, x, w ):
    """the integral of `density` on each cell of the diagram"""
    return numpy.asarray( PowerDiagram( x, weights = w, distribution = density, kernel_dtype = "FP64" ).measures.value ).reshape( -1 ).astype( float )


def power_nearest( x, w, y ):
    """`( min_i | y - x_i |^2 - w_i, the i )` for each `y` ( a nearest neighbour one dimension up )"""
    top = w.max()
    dist, i = cKDTree( numpy.column_stack( [ x, numpy.sqrt( top - w ) ] ) ).query( numpy.column_stack( [ y, numpy.zeros( len( y ) ) ] ) )
    return dist ** 2 - top, i


def blurred_grid( grid, sigma ):
    return gaussian_filter( grid, sigma * len( grid ), mode = "reflect" ) if sigma > 0 else grid


def histogram( y, resolution ):
    return numpy.histogram2d( y[ :, 0 ], y[ :, 1 ], bins = resolution, range = [ [ 0, 1 ], [ 0, 1 ] ] )[ 0 ]


class Target:
    grid    : numpy.ndarray    # the mass on the pixels: what is blurred
    support : numpy.ndarray    # points where there is mass

    def __init__( self, grid, support ):
        self.grid, self.support = grid / grid.mean(), support
        self.spread = lru_cache( maxsize = 64 )( self._spread )

    def _spread( self, sigma, floor ):
        """the density blurred by `sigma`, plus a uniform floor of `floor` times the mean density"""
        return image( blurred_grid( self.grid, sigma ) + floor )

    def revive( self, x, w, empty ):
        """the weights of the `empty` cells raised until each takes its first point of the support"""
        p, _ = power_nearest( x[ ~empty ], w[ ~empty ], self.support )
        w = w.copy()
        for i in numpy.nonzero( empty )[ 0 ]:
            w[ i ] = ( ( ( self.support - x[ i ] ) ** 2 ).sum( 1 ) - p ).min() + 1e-9
        return w


class ImageTarget( Target ):
    def __init__( self, grid ):
        c = ( numpy.argwhere( grid > 1e-3 * grid.mean() ) + 0.5 ) / len( grid )
        super().__init__( grid, c )
        self.density = image( grid )
        self.exact = sdot_image( grid )                  # ( for the solver of the library )

    def masses( self, x, w ):
        return masses_of( self.density, x, w )


class DiracTarget( Target ):
    """equal diracs: the mass of a cell is the number of points in it"""
    def __init__( self, y, resolution = 512 ):
        super().__init__( histogram( y, resolution ), y )
        self.y = y

    def masses( self, x, w ):
        return numpy.bincount( power_nearest( x, w, self.y )[ 1 ], minlength = len( x ) ) / len( self.y )


def pixel_grid_test( size ):
    """a smooth positive density, for `check_matrix.py`"""
    c = ( numpy.arange( size ) + 0.5 ) / size
    X, Y = numpy.meshgrid( c, c, indexing = "ij" )
    return 1 + 0.5 * numpy.sin( 5 * X ) * numpy.cos( 3 * Y )
