"""Scenes of states: a cell has the colour of the direction of its crystal, the defects are dots over it"""
import numpy as np

from lattice import defects
from lattice.energy import Energy

DIRECTION = "direction (°)"
COLOURS = dict( map = "cyclic", between = ( 0, 60 ) )      # the options of a scene that shows directions


def draw_state( page, title, x, box, caption = "", **options ):
    """a scene of `page`: the cells of the state `x`, over the torus"""
    scene = page.scene( title, caption, **COLOURS, **options )
    energy = Energy( box )
    energy.evaluate( x )
    d, x = energy.diagram, x % box
    polygons = cells( d, x )
    start = np.cumsum( [ 0, *( len( q ) for q in polygons ) ] )
    angle = np.degrees( np.angle( defects.orientation( d, len( x ) ) ) ) / 6 % 60
    scene.faces( "cellules", edges = True, field = DIRECTION ).set( np.concatenate( polygons ), [ np.arange( a, b ) for a, b in zip( start, start[ 1: ] ) ], fields = { DIRECTION: angle } )
    sides = defects.coordination( d, len( x ) )
    size = 0.22
    scene.cloud( "moins de 6 voisins", color = "#d32f2f" ).set( x[ sides < 6 ], size )
    scene.cloud( "plus de 6 voisins", color = "light-dark( #000, #fff )" ).set( x[ sides > 6 ], size )
    return scene


def cells( d, x ):
    """the polygon of each cell: its vertices, once each, turned around their middle"""
    res = [ ]
    for i, rows in enumerate( np.split( np.argsort( d.i, kind = "stable" ), np.cumsum( np.bincount( d.i, minlength = len( x ) ) )[ :-1 ] ) ):
        ends = np.unique( np.round( np.concatenate( [ d.p[ rows ], d.q[ rows ] ] ), 9 ), axis = 0 )
        y = ends - ends.mean( 0 )
        res.append( x[ i ] + ends[ np.argsort( np.arctan2( y[ :, 1 ], y[ :, 0 ] ) ) ] )
    return res
