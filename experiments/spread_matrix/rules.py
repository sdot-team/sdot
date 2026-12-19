"""How spread the density of the matrix is at each iteration: `rule( history, w ) -> ( sigma, floor )`"""

import numpy


def fixed( sigma, floor ):
    return lambda history, w: ( sigma, floor )


def decreasing( start, ratio, floor ):
    """`start, start / ratio, ...`, whatever happens"""
    return lambda history, w: ( quantized( start / ratio ** len( history ) ), floor )


def travelled( factor, forget, floor, start = 0.25, norm = "walk_max", floor_follows = False ):
    """the distance left is guessed from the distances made: the max of those of the last iterations, each forgotten by `forget`
    per iteration. `floor_follows`: the floor goes down with the width"""
    def rule( history, w ):
        if not history:
            return start, floor
        far = max( getattr( h, norm ) * forget ** k for k, h in enumerate( reversed( history ) ) )
        sigma = quantized( min( factor * far, start ) )
        return sigma, floor * min( 1.0, sigma / start ) if floor_follows else floor
    return rule


def oracle( x, w_ref, factor, floor, start = 0.25, quantile = 1.0 ):
    """the distance left, KNOWN: the one between the walls of now and those of the solution `w_ref` ( what a filter can hope for )"""
    from scipy.spatial import cKDTree
    i = numpy.repeat( numpy.arange( len( x ) ), 6 )
    j = cKDTree( x ).query( x, 7 )[ 1 ][ :, 1: ].reshape( -1 )
    gap = numpy.linalg.norm( x[ i ] - x[ j ], axis = 1 )
    def rule( history, w ):
        dw = w_ref - w
        left = numpy.quantile( numpy.abs( dw[ i ] - dw[ j ] ) / ( 2 * gap ), quantile )
        return quantized( min( factor * left, start ) ), floor
    return rule


def quantized( sigma, per_octave = 4, smallest = 2e-4 ):
    """a few widths only ( the blurred images are kept ); under a tenth of a pixel, none"""
    return 0.0 if sigma < smallest else float( 2.0 ** ( numpy.round( numpy.log2( sigma ) * per_octave ) / per_octave ) )
