"""The colours of a scene: a scale without end, and the table of those in use."""
import colorsys

import numpy as np

# The hue goes around the wheel by the golden section of a turn: whatever the number of colours, two that follow each other are far apart
GOLDEN_STRIDE = 0.6180339887498949      # φ - 1


def scale_color( index ):
    """The colour number `index` of the scale: a function of the index, and of nothing else."""
    index = int( index )
    # the hues of 13 or 21 steps are close again: two short cycles, on the saturation and on the value, tell them apart
    return colorsys.hsv_to_rgb( index * GOLDEN_STRIDE % 1.0, 0.55 + 0.13 * ( index % 3 ), 0.95 - 0.13 * ( index % 2 ) )


def rgb( color ):
    """`"#rgb"`, `"#rrggbb"` or `( r, g, b )` in [ 0, 1 ]: three floats in [ 0, 1 ]"""
    if isinstance( color, str ):
        s = color.lstrip( "#" )
        if len( s ) == 3:
            s = "".join( 2 * c for c in s )
        return tuple( int( s[ i : i + 2 ], 16 ) / 255 for i in ( 0, 2, 4 ) )
    return tuple( float( c ) for c in color )[ :3 ]


def is_pair( color ):
    """two colours, `( light, dark )`, one per theme; not the three components of one"""
    return isinstance( color, ( tuple, list ) ) and len( color ) == 2 and all( isinstance( c, ( str, tuple, list ) ) for c in color )


def pair( color ):
    """`( light, dark )`, the same one twice when there is only one"""
    return tuple( rgb( c ) for c in ( color if is_pair( color ) else ( color, color ) ) )


def darker( color, factor = 0.72 ):
    """the same hue, darkened: that of the edges of a face"""
    return tuple( darker( c, factor ) for c in color ) if is_pair( color ) else tuple( c * factor for c in rgb( color ) )


def css( color ):
    """the same for a page, which takes the one of its theme"""
    light, dark = ( "#" + "".join( f"{ round( 255 * c ):02x}" for c in one ) for one in pair( color ) )
    return light if light == dark else f"light-dark( { light }, { dark } )"


class Palette:
    """The distinct colours of a scene, with their opacity: what is drawn only carries the number of its own."""

    def __init__( self ):
        self.both    = [ ]           # ( light, dark ), each as ( r, g, b, a )
        self.numbers = { }

    def number( self, color, opacity = 1.0 ):
        both = tuple( ( *c, float( opacity ) ) for c in pair( color ) )
        if both not in self.numbers:
            self.numbers[ both ] = len( self.both )
            self.both.append( both )
        return self.numbers[ both ]

    @property
    def light( self ):
        return [ light for light, _ in self.both ]

    def of( self, numbers ):
        """the colours with these numbers, `[ n, 4 ]`; a pair of such arrays when the themes differ"""
        light, dark = np.asarray( self.both, float ).reshape( -1, 2, 4 )[ np.asarray( numbers, int ) ].transpose( 1, 0, 2 )
        return light if np.array_equal( light, dark ) else ( light, dark )
