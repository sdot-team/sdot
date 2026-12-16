"""What is drawn at one instant: chunks of points, edges and faces that refer to one pool of positions, and polytopes given by their half-spaces."""
from dataclasses import dataclass, field
from hashlib import blake2b

import numpy as np


@dataclass
class Points:
    """`index [ n ]` in the pool. `radius [ n ]`, 0 for a dot; `matrices [ n, 4 ]` for ellipses ( a row of 0: a disc ); `fields { name: [ n ] }`"""
    index: np.ndarray
    radius: np.ndarray
    matrices: np.ndarray | None
    color: int
    fields: dict
    layer: str | None = None
    view: str | None = None


@dataclass
class Edges:
    """`index [ m, 2 ]` in the pool"""
    index: np.ndarray
    color: int
    layer: str | None = None
    view: str | None = None


@dataclass
class Faces:
    """`corners`, the indices in the pool of those of each face one after the other; `sizes`, how many each one has"""
    corners: np.ndarray
    sizes: np.ndarray
    color: int


@dataclass
class Polytope:
    """`{ x : directions @ x <= offsets }`"""
    directions: np.ndarray
    offsets: np.ndarray
    color: int
    edges: bool


@dataclass
class Image:
    """values on a grid of the plane ( of the space, for a volume ), between two corners"""
    values: np.ndarray
    lo: list | None
    hi: list | None
    between: tuple | None
    map: str | None = None
    opacity: float = 1.0
    layer: str | None = None
    view: str | None = None


class Pool:
    """Positions, each array kept once: the faces and the edges of a cell are given the same one ( the same numbers: an array that enters sdot may be copied on the way )."""

    def __init__( self ):
        self.blocks = [ ]
        self.places = { }               # what an array holds -> ( its first index, how many )
        self.framed = { }               # those that say what the camera has in the picture
        self.size   = 0

    def add( self, positions, frames = True ):
        """`( first, nb )`: where these positions are. `frames`: whether the camera must show them"""
        p = np.asarray( positions, dtype = np.float32 )
        p = np.ascontiguousarray( p.reshape( -1, p.shape[ -1 ] ) )
        key = p.shape, blake2b( p, digest_size = 16 ).digest()
        if key not in self.places:
            self.places[ key ] = self.size, len( p )
            self.blocks.append( p )
            self.size += len( p )
        if frames:
            self.framed[ key ] = p
        return self.places[ key ]

    @property
    def framing( self ):
        return list( self.framed.values() )

    def positions( self, nb_dims ):
        return np.concatenate( self.blocks ) if self.blocks else np.zeros( ( 0, nb_dims ), np.float32 )


@dataclass
class Frame:
    values: tuple | None                                       # where it is on each axis; None: what is drawn in every frame
    pool: Pool          = field( default_factory = Pool )
    points: list        = field( default_factory = list )
    edges: list         = field( default_factory = list )
    faces: list         = field( default_factory = list )
    polytopes: list     = field( default_factory = list )
    images: list        = field( default_factory = list )
    volumes: dict       = field( default_factory = dict )       # view -> Image
    windows: dict       = field( default_factory = dict )       # name of the window -> Image
    sources: tuple | None = None                                # what its cells can be computed again from: ( kind, arrays, meta )

    def box( self ):
        """`( lo, hi )` of what the camera must show; None when nothing says it"""
        return box_of( self.pool.framing )


def box_of( blocks ):
    blocks = [ b for b in blocks if len( b ) ]
    if not blocks:
        return None
    return np.min( [ np.nanmin( b, axis = 0 ) for b in blocks ], axis = 0 ), np.max( [ np.nanmax( b, axis = 0 ) for b in blocks ], axis = 0 )
