"""What a state looks like, as a crystal: coordination, local orientation, grains"""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components


def coordination( d, n, short = 0.0 ):
    """number of neighbours; edges shorter than `short` are not counted"""
    return np.bincount( d.i[ d.length > short ], minlength = n )


def orientation( d, n ):
    """the bond order psi_6 ( complex ) of each dirac, weighted by the lengths of the edges"""
    bonds = d.length * np.exp( 6j * np.arctan2( d.delta[ :, 1 ], d.delta[ :, 0 ] ) )
    total = np.bincount( d.i, d.length, n )
    return ( np.bincount( d.i, bonds.real, n ) + 1j * np.bincount( d.i, bonds.imag, n ) ) / total


def grains( d, n, degrees = 3.0, order = 0.8 ):
    """a label per dirac: neighbours that are both ordered and turned by less than `degrees` are in the same grain"""
    psi = orientation( d, n )
    turn = np.degrees( np.abs( np.angle( psi[ d.i ] * np.conj( psi[ d.j ] ) ) ) ) / 6
    same = ( turn < degrees ) & ( np.abs( psi[ d.i ] ) > order ) & ( np.abs( psi[ d.j ] ) > order )
    return connected_components( sp.csr_matrix( ( np.ones( same.sum() ), ( d.i[ same ], d.j[ same ] ) ), ( n, n ) ), False )[ 1 ]


def summary( d, n ):
    sizes = np.bincount( grains( d, n ) )
    return dict( defects = float( np.mean( coordination( d, n ) != 6 ) ), order = float( abs( orientation( d, n ).mean() ) ),
                 grains = int( np.sum( sizes >= 0.02 * n ) ), largest = float( sizes.max() / n ) )
