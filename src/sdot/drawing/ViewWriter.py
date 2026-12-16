"""The frames of a `Visualizer`, given to a view of `sviz`.

What is drawn in a frame goes into few items, one per kind and per layer, each with a colour per element: a diagram of 10000 cells is one item of faces and one of edges. They all refer to the
positions of the frame, which are written once."""
from collections import defaultdict

import numpy as np

from .Frame import box_of
from .Palette import css, is_pair, rgb


class ViewWriter:
    def __init__( self, viz, path, following, page ):
        import sviz

        self.viz   = viz
        self.timed = following or len( viz.frames ) > 1          # else nothing depends on the frame, and the page has no slider
        self.view  = sviz.View( path, viz.title, instant = viz.frame_axes, fps = viz.fps, playable = viz.playable, layout = viz.layout,
                                **{ "one_file": not following, "theme": _theme_of( viz.background ), **page } )
        self.scenes  = { }          # view -> Scene
        self.windows = { }          # name -> its Image
        self.items   = { }          # what it is -> the item
        self.charts  = { }          # name -> Chart
        self.lines   = [ ]          # ( line, curve ), one per curve
        self.written = None         # what there was of what is shared, when it was written

    def write( self, frame ):
        self._write_shared()
        at = self._at( frame )
        self._write_shapes( frame, "", at )
        for view, volume in frame.volumes.items():
            self._item( ( "volume", view ), lambda scene: scene.volume( "volume", corners = ( volume.lo, volume.hi ), levels = ( self.viz.density or { } ).get( "contours" ) ), view ).set( volume.values, at = at )
        for name, image in frame.windows.items():
            if name not in self.windows:
                self.windows[ name ] = self.view.scene( name ).image( name, map = image.map, between = image.between )
            self.windows[ name ].set( image.values, at = at )
        self._write_curves()

    def close( self ):
        self.view.close()
        return self.view.path

    # ---- points, edges, faces, cells -----------------------------------------------------------

    def _write_shared( self ):
        shared  = self.viz.shared
        content = shared.pool.size, *( len( c ) for c in ( shared.points, shared.edges, shared.faces, shared.polytopes, shared.images ) )
        if content != self.written:
            self.written = content
            self._write_shapes( shared, "shared ", None )
            for k, image in enumerate( shared.images ):
                self._item( ( "image", k ), lambda scene: scene.image( image.layer or "image", corners = ( image.lo, image.hi ), map = image.map, between = image.between, opacity = image.opacity,
                                                                       shown = self._shown( image ) ), image.view ).set( image.values )

    def _write_shapes( self, frame, kept, at ):
        """`kept`: before the names of the items, for those that do not depend on the frame"""
        viz, p, box = self.viz, frame.pool.positions( self.viz.nb_dims or 2 ), self._box( frame )
        colors = lambda chunks, sizes: viz.palette.of( np.repeat( [ c.color for c in chunks ], sizes ) )
        drawn  = set()

        def to( key, make, view = None ):
            drawn.add( ( kept, *key ) )
            return self._item( ( kept, *key ), make, view )

        if frame.faces:
            faces = np.split( np.concatenate( [ c.corners for c in frame.faces ] ), np.cumsum( np.concatenate( [ c.sizes for c in frame.faces ] ) )[ :-1 ] )
            to( ( "faces", ), lambda scene: scene.faces( "faces" ) ).set( p, faces, colors = colors( frame.faces, [ len( c.sizes ) for c in frame.faces ] ), box = box, at = at )

        for with_edges in ( True, False ):
            cells = [ c for c in frame.polytopes if c.edges == with_edges ]
            if cells:
                to( ( "cells", with_edges ), lambda scene: scene.cells( "faces", edges = with_edges ) ).set( [ ( c.directions, c.offsets ) for c in cells ], colors = colors( cells, 1 ), box = box, at = at )

        for ( layer, view ), chunks in _by( frame.edges, lambda c: ( c.layer, c.view ) ):
            item = to( ( "edges", layer, view ), lambda scene: scene.edges( layer or "edges", shown = self._shown( chunks[ 0 ] ) ), view )
            item.set( p, np.concatenate( [ c.index for c in chunks ] ), colors = colors( chunks, [ len( c.index ) for c in chunks ] ), box = box, at = at )

        for ( layer, view, sized ), chunks in _by( [ part for c in frame.points for part in _dots_and_discs( c ) ], lambda c: ( c.layer, c.view, bool( c.radius[ 0 ] ) ) ):
            density = viz.density if sized and viz.density else { }
            item = to( ( "points", layer, view, sized ), lambda scene: scene.cloud( layer or "points", shown = self._shown( chunks[ 0 ] ), field = viz.field,
                       **( { "density": density[ "field" ] or 1.0, "power": density[ "power" ] } if density else { } ) ), view )
            item.set( p[ np.concatenate( [ c.index for c in chunks ] ) ], radius = np.concatenate( [ c.radius for c in chunks ] ) if sized else None, matrices = _matrices( chunks ),
                      colors = colors( chunks, [ len( c.index ) for c in chunks ] ), fields = _fields( chunks ), box = box, at = at )

        for key, item in self.items.items():                       # what this frame does not draw
            if key[ 0 ] == kept and key not in drawn and at is not None:
                _empty( item, viz.nb_dims, at )

    def _box( self, frame ):
        """what the camera must show of this frame; all that is there when nothing in the whole scene says it"""
        if any( f.pool.framing for f in ( self.viz.shared, *self.viz.frames ) ):
            return frame.box()
        return box_of( frame.pool.blocks )

    def _shown( self, chunk ):
        return chunk.layer is None or self.viz.layers[ chunk.layer, chunk.view ]

    def _at( self, frame ):
        if not self.timed:
            return None
        return frame.values if len( frame.values ) > 1 else frame.values[ 0 ]

    # ---- windows -------------------------------------------------------------------------------

    def _item( self, key, make, view = None ):
        """the one of this name, made in its scene the first time; what is in no view in particular is seen in all of them"""
        if key not in self.items:
            if not self.scenes:
                self._open_scenes()
            names = [ view ] if view is not None else list( self.scenes )
            self.items[ key ] = make( self.scenes[ names[ 0 ] ] )
            for name in names[ 1: ]:
                self.scenes[ name ].show( self.items[ key ] )
        return self.items[ key ]

    def _open_scenes( self ):
        viz, options = self.viz, { }
        if viz.cut:
            options |= { "cut": viz.cut[ "corner" ] or True, "octant": viz.cut[ "octant" ] }
        if viz.density:
            options |= { "show": viz.density[ "show" ], "top": viz.density[ "vmax" ], "rims": viz.density[ "outline" ] }
        if viz.background is not None:
            options[ "background" ] = css( viz.background )
        for name in viz.views or [ None ]:
            source = ( viz.density or { } ).get( "source" )
            source = source.get( name ) if isinstance( source, dict ) else source
            camera = next( iter( self.scenes.values() ), None )
            self.scenes[ name ] = self.view.scene( name or viz.title, camera = camera, source = "cloud" if source == "particles" else source, opacity = viz.face_opacity, by_depth = viz.depth_colors,
                                                   smooth = viz.smooth, **options )

    def _write_curves( self ):
        viz = self.viz
        for k, curve in enumerate( viz.curves ):
            if k == len( self.lines ):
                name = curve[ "name" ]
                if name not in self.charts:
                    hidden = not any( c[ "visible" ] for c in viz.curves if c[ "name" ] == name )
                    self.charts[ name ] = self.view.chart( name, log = curve[ "log" ], x_is_instant = viz.frame_axes[ 0 ] if self.timed else False, away = hidden )
                self.lines.append( [ self.charts[ name ].line( color = None if curve[ "color" ] is None else css( curve[ "color" ] ) ), None ] )
            line, before = self.lines[ k ]
            if curve is not before:
                line.set( curve[ "x" ], curve[ "y" ] )
                self.lines[ k ][ 1 ] = curve


def _theme_of( background ):
    """the one in which what is written can be read: a colour that does not depend on the theme decides it"""
    if background is None or is_pair( background ):
        return "auto"
    r, g, b = rgb( background )
    return "light" if 0.3 * r + 0.6 * g + 0.1 * b > 0.5 else "dark"


def _by( chunks, key ):
    """`[ ( key, its chunks ), ... ]`, in the order they came"""
    groups = defaultdict( list )
    for c in chunks:
        groups[ key( c ) ].append( c )
    return groups.items()


def _dots_and_discs( points ):
    """those without a radius and the others, apart: a page gives a size to the first ones"""
    from dataclasses import replace
    dots = points.radius == 0
    if dots.all() or not dots.any():
        return [ points ]
    return [ replace( points, index = points.index[ s ], radius = points.radius[ s ], matrices = None if points.matrices is None else points.matrices[ s ],
                      fields = { k: v[ s ] for k, v in points.fields.items() } ) for s in ( dots, ~dots ) ]


def _matrices( chunks ):
    """`[ n, 2, 2 ]` when there are ellipses, a disc being one too"""
    if all( c.matrices is None for c in chunks ):
        return None
    of = [ ]
    for c in chunks:
        m = np.zeros( ( len( c.index ), 4 ), np.float32 ) if c.matrices is None else c.matrices
        of.append( np.where( m.any( axis = 1, keepdims = True ), m, c.radius[ :, None ] * np.array( [ 1, 0, 0, 1 ] ) ) )
    return np.concatenate( of ).reshape( -1, 2, 2 )


def _fields( chunks ):
    """`{ name: [ n ] }`, NaN where a chunk has no such field"""
    names = dict.fromkeys( k for c in chunks for k in c.fields )
    return { k: np.concatenate( [ c.fields.get( k, np.full( len( c.index ), np.nan, np.float32 ) ) for c in chunks ] ) for k in names }


def _empty( item, nb_dims, at ):
    """nothing of it from this instant on"""
    nothing = np.zeros( ( 0, nb_dims ), np.float32 )
    if item.kind == "cells":
        item.set( [ ], at = at )
    elif item.kind == "faces":
        item.set( nothing, [ ], at = at )
    elif item.kind == "edges":
        item.set( nothing, np.zeros( ( 0, 2 ), int ), at = at )
    elif item.kind == "cloud":
        item.set( nothing, at = at )
