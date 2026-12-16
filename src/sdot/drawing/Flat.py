"""All the frames of a scene as single arrays: one pool of positions, and indices in it."""
from functools import cached_property

import numpy as np


class Flat:
    """Those of a `Visualizer`, as they are now. What is drawn in every frame comes first."""

    def __init__( self, viz ):
        self.frames  = [ viz.shared, *viz.frames ]
        self.palette = viz.palette
        self.nb_dims = viz.nb_dims or 2
        self.several = len( viz.frame_axes ) > 1
        self.starts  = np.cumsum( [ 0, *( f.pool.size for f in self.frames ) ] )

    @cached_property
    def positions( self ):
        return np.concatenate( [ f.pool.positions( self.nb_dims ) for f in self.frames ] )

    # each one over all the frames, or over some of them, by their rank ( 0: what they share )

    def polygons( self, ranks = None ):
        return [ [ int( i ) for i in corners ] for k, f in self._of( ranks ) for c in f.faces
                 for corners in np.split( c.corners + self.starts[ k ], np.cumsum( c.sizes )[ :-1 ] ) if len( c.sizes ) ]

    def polygon_colors( self, ranks = None ):
        return self._cat( ranks, lambda f, _: [ np.full( len( c.sizes ), c.color ) for c in f.faces ], np.uint16 )

    def edges( self, ranks = None ):
        return self._cat( ranks, lambda f, start: [ c.index + start for c in f.edges ], np.int32, 2 )

    def edge_colors( self, ranks = None ):
        return self._cat( ranks, lambda f, _: [ np.full( len( c.index ), c.color ) for c in f.edges ], np.uint16 )

    def points( self, ranks = None ):
        return self._cat( ranks, lambda f, start: [ c.index + start for c in f.points ], np.int32 )

    def point_colors( self, ranks = None ):
        return self._cat( ranks, lambda f, _: [ np.full( len( c.index ), c.color ) for c in f.points ], np.uint16 )

    def point_radii( self, ranks = None ):
        return self._cat( ranks, lambda f, _: [ c.radius for c in f.points ], np.float32 )

    def point_matrices( self, ranks = None ):
        return self._cat( ranks, lambda f, _: [ np.zeros( ( len( c.index ), 4 ) ) if c.matrices is None else c.matrices for c in f.points ], np.float32, 4 )

    def polytopes( self, ranks = None ):
        """`[ ( directions, offsets, rgba, edges ), ... ]`"""
        return [ ( p.directions, p.offsets, self.palette.light[ p.color ], p.edges ) for _, f in self._of( ranks ) for p in f.polytopes ]

    def frame( self, i ):
        ranks, values = ( 0, i % ( len( self.frames ) - 1 ) + 1 ), self.frames[ i % ( len( self.frames ) - 1 ) + 1 ].values
        return { "value": values if self.several else values[ 0 ],
                 **{ name: getattr( self, name )( ranks ) for name in ( "polygons", "polygon_colors", "edges", "edge_colors", "points", "point_colors",
                                                                        "point_radii", "point_matrices", "polytopes" ) } }

    def _of( self, ranks ):
        return [ ( k, f ) for k, f in enumerate( self.frames ) if ranks is None or k in ranks ]

    def _cat( self, ranks, chunks, dtype, *width ):
        found = [ np.asarray( a ).reshape( -1, *width ) for k, f in self._of( ranks ) for a in chunks( f, self.starts[ k ] ) ]
        return np.concatenate( found ).astype( dtype ) if found else np.zeros( ( 0, *width ), dtype )
