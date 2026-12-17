"""The power diagram of weighted points on a torus, by the convex hull of the lifted points and of their nearby images"""
from dataclasses import dataclass

import numpy as np
from scipy.spatial import ConvexHull


@dataclass
class Diagram:
    """Each edge is there twice, once from each side. Positions are relative to the seed x_i"""
    i: np.ndarray           # [ e ] the cell
    j: np.ndarray           # [ e ] the neighbour
    delta: np.ndarray       # [ e, 2 ] x_j - x_i, of the right image
    dist: np.ndarray        # [ e ] its length
    p: np.ndarray           # [ e, 2 ] the ends of the edge
    q: np.ndarray
    length: np.ndarray      # [ e ]
    mass: np.ndarray        # [ n ] area of the cells
    first: np.ndarray       # [ n, 2 ] int ( y - x_i )
    second: np.ndarray      # [ n ] int |y - x_i|^2


def power_diagram( x, psi, box, margin = 6.0 ):
    """cells { y: |y - x_i|^2 - psi_i <= |y - x_j|^2 - psi_j }; `margin`: how far images are taken, enlarged if too short"""
    area = box.prod()
    while True:
        res = _with_margin( x, psi, box, min( margin * np.sqrt( area / len( x ) ), box.min() ) )
        if abs( res.mass.sum() - area ) < 1e-9 * area:
            return res
        if margin * np.sqrt( area / len( x ) ) > box.min():
            raise RuntimeError( "the cells do not cover the torus" )
        margin *= 2


def _with_margin( x, psi, box, margin ):
    points, index = _with_images( x % box, box, margin )
    hull = ConvexHull( np.column_stack( [ points, np.sum( points ** 2, 1 ) - psi[ index ] ] ) )
    lower = hull.equations[ :, 2 ] < -1e-12
    # the plane z = 2 c . x + cte of a lower facet gives the vertex c of the diagram
    centers = np.full( ( len( lower ), 2 ), np.nan )
    centers[ lower ] = -hull.equations[ lower, :2 ] / ( 2 * hull.equations[ lower, 2: 3 ] )

    f = np.repeat( np.arange( len( lower ) ), 3 )
    g = hull.neighbors.ravel()
    a, b = hull.simplices[ :, [ 1, 2, 0 ] ].ravel(), hull.simplices[ :, [ 2, 0, 1 ] ].ravel()
    kept = ( f < g ) & lower[ f ] & lower[ g ]
    f, g, a, b = f[ kept ], g[ kept ], a[ kept ], b[ kept ]
    a, b, f, g = np.r_[ a, b ], np.r_[ b, a ], np.r_[ f, f ], np.r_[ g, g ]
    own = a < len( x )                                         # ( the points themselves come before their images )
    a, b, f, g = a[ own ], b[ own ], f[ own ], g[ own ]
    return _integrated( len( x ), index[ a ], index[ b ], points[ b ] - points[ a ], centers[ f ] - points[ a ],
                        centers[ g ] - points[ a ], psi )


def _with_images( x, box, margin ):
    points, index = [ x ], [ np.arange( len( x ) ) ]
    for sx in ( -1, 0, 1 ):
        for sy in ( -1, 0, 1 ):
            if sx or sy:
                y = x + box * ( sx, sy )
                near = np.all( ( y > -margin ) & ( y < box + margin ), 1 )
                points.append( y[ near ] ); index.append( np.flatnonzero( near ) )
    return np.concatenate( points ), np.concatenate( index )


def _integrated( n, i, j, delta, p, q, psi ):
    """the integrals over the cells, sums of signed triangles ( x_i, p, q )"""
    dist = np.linalg.norm( delta, axis = 1 )
    length = np.linalg.norm( q - p, axis = 1 )
    height = ( dist ** 2 + psi[ i ] - psi[ j ] ) / ( 2 * dist )
    tri = height * length / 2
    total = lambda w: np.bincount( i, w, n )
    s = p + q
    return Diagram( i, j, delta, dist, p, q, length, total( tri ),
                    np.stack( [ total( tri * s[ :, 0 ] / 3 ), total( tri * s[ :, 1 ] / 3 ) ], 1 ),
                    total( tri / 6 * np.sum( p * p + q * q + p * q, 1 ) ) )
