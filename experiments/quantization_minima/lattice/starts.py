"""Starting states, on a torus where a perfect hexagonal lattice fits: `( positions, box )`, cells of area 1"""
import numpy as np

SPACING = np.sqrt( 2 / np.sqrt( 3 ) )      # between neighbours


def crystal( side ):
    """about side^2 diracs, in a box as square as the lattice allows"""
    rows = 2 * round( side * np.sqrt( 2 / np.sqrt( 3 ) ) / 2 )
    cols = round( side * side / rows )
    i, j = np.meshgrid( np.arange( cols ), np.arange( rows ), indexing = "ij" )
    x = SPACING * np.stack( [ i + 0.5 * ( j % 2 ), j * np.sqrt( 3 ) / 2 ], -1 ).reshape( -1, 2 )
    return x, SPACING * np.array( [ cols, rows * np.sqrt( 3 ) / 2 ] )


def random( side, rng ):
    x, box = crystal( side )
    return rng.random( x.shape ) * box, box


def rotated_grain( side, radius, degrees ):
    """a perfect crystal whose disc of `radius` ( in spacings ) is turned: the number of diracs does not change"""
    x, box = crystal( side )
    y = x - box / 2 + 1e-3
    inside = np.linalg.norm( y, axis = 1 ) < radius * SPACING
    c, s = np.cos( np.radians( degrees ) ), np.sin( np.radians( degrees ) )
    y[ inside ] = y[ inside ] @ np.array( [ [ c, s ], [ -s, c ] ] )
    return y + box / 2, box
