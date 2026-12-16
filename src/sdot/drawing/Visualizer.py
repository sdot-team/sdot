"""Collects what the objects of sdot draw, in any dimension; the choice of an output comes afterwards.

    viz = sdot.Visualizer( "Lloyd", frame_axis = "iteration" )
    for it, pd in enumerate( diagrams ):
        if it:
            viz.new_frame( it )                        # what follows is seen from there on
        viz.add( pd, opacity = 0.35 )                  # an object that has an `add_to_viz`
        viz.add_points( centers, color = "#d62728" )   # or points, edges, faces, polytopes of one's own
    viz.write_view( "lloyd.view" )                     # a page ( `sviz` ), or `write_vtk( "lloyd.vtu" )` for ParaView

The dimension is that of the position vectors. Beyond 3, one sees a slice.
"""
from pathlib import Path

import numpy as np

from .Flat import Flat
from .Frame import Edges, Faces, Frame, Image, Points, Polytope, box_of
from .Palette import Palette, darker, pair, scale_color


class Visualizer:
    """A scene: what is drawn, frame by frame.

    `frame_axis`: what the frames follow, a time or a parameter; or a tuple of names when they follow several ( see `new_frame` ). `frame_value`: where the first
    frame is. `playable`: whether an axis has a button that plays it, a bool for all or one per axis; `fps`: how many frames per second then. `smooth`: the points
    glide from one frame to the next, when there are as many.

    `background`: a colour, or two, `( light, dark )`, one per theme; that of the theme by default. `face_opacity`: what the opacities of the faces are multiplied by when the
    page opens. `depth_colors`: in 3D, the points are coloured by how far they are, which is how a lone cloud is read. `field`: the one of `add_points( fields = )` that
    colours the points when the page opens.

    `views`: names of scenes side by side, with one camera and one cut. What is added with `view = name` is seen in that one only. `layout`: where the windows are when the page
    opens, as rows of names ( views, windows of `add_image`, curves ), say `[ [ "object", "cloud" ], "loss" ]`.

    `store = path`: the view is written there as the frames are made, and each one is forgotten once the next one begins: for a long run, that one looks at while it goes on.
    `close()` ends it. `page`: the options of `write_view` for it, as a dict.
    """

    def __init__( self, title = "sdot", background = None, frame_axis = "time", playable = True, fps = 5.0, frame_value = 0.0, depth_colors = False, smooth = False,
                  face_opacity = 1.0, field = None, views = None, layout = None, store = None, page = None ):
        self.title        = title
        self.background   = background
        self.frame_axis   = frame_axis
        self.frame_axes   = ( frame_axis, ) if isinstance( frame_axis, str ) else tuple( frame_axis )
        self.playable     = playable
        self.fps          = fps
        self.depth_colors = depth_colors
        self.smooth       = smooth
        self.face_opacity = float( face_opacity )
        self.field        = field
        self.views        = [ str( v ) for v in views or () ]
        self.layout       = layout

        self.nb_dims      = None                     # that of the first positions
        self.palette      = Palette()
        self.next_rank    = 0                        # of the next colour of the scale; 0 again at each frame
        self.layers       = { }                      # ( name, view ) -> shown when the page opens
        self.curves       = [ ]                      # see `add_curve`
        self.cut          = None                     # see `set_cut`
        self.density      = None                     # see `set_density`

        self.shared       = Frame( None )            # what is drawn in every frame
        self.frames       = [ Frame( self._values( frame_value ) ) ]
        self.nb_forgotten = 0                        # with `store`: the frames already written
        self._writer      = self._writer_of( store, following = True, **( page or { } ) ) if store is not None else None

    # ---- colours -------------------------------------------------------------------------------

    def color_at( self, index ):
        """The colour number `index` of the scale: that of an object that has a number of its own, such as the cell of a dirac. It depends on nothing else, so that the cell keeps it from
        one frame to the next, whatever happens to the others."""
        return scale_color( index )

    def next_color( self ):
        """the one that an `add_*` without `color` would take, without taking it"""
        return scale_color( self.next_rank )

    def reserve_colors( self, nb = 1 ):
        """Takes `nb` colours that follow each other, and returns the number of the first one. For an object made of several, which colours each part by its rank: a part that is not drawn does
        not shift the others."""
        first = self.next_rank
        self.next_rank += int( nb )
        return first

    def take_color( self ):
        """Takes one colour: for an object that draws several things in the same"""
        return scale_color( self.reserve_colors() )

    darker = staticmethod( darker )

    def _color( self, color, opacity ):
        return self.palette.number( self.take_color() if color is None else color, opacity )

    # ---- frames --------------------------------------------------------------------------------

    def new_frame( self, value = None ):
        """What is added from now on belongs to another frame, a complete state that shares nothing with the others, except what is `shared`.

        `value`: where it is on the axis, its rank by default. With several axes, one value per axis, or a dict of those that change: `{ "iteration": 3 }`. The numbers of the colours start again from
        0, so that what is drawn at the same rank has the same colour in every frame."""
        if value is None:
            value = { self.frame_axes[ 0 ]: self.nb_frames }
        values = self._values( value )
        if self._writer is not None:
            self._write_frame()
            self.frames.clear()
            self.nb_forgotten += 1
        self.frames.append( Frame( values ) )
        self.next_rank = 0
        return self

    @property
    def nb_frames( self ):
        return self.nb_forgotten + len( self.frames )

    def _values( self, value ):
        """one float per axis"""
        axes = self.frame_axes
        if isinstance( value, dict ):
            unknown = set( value ) - set( axes )
            if unknown:
                raise ValueError( f"Visualizer: unknown frame axes { sorted( unknown ) } ( axes: { axes } )" )
            return tuple( float( value.get( a, before ) ) for a, before in zip( axes, self.frames[ -1 ].values ) )
        values = tuple( float( v ) for v in np.ravel( value ) )
        if len( values ) == 1:
            values *= len( axes )
        if len( values ) != len( axes ):
            raise ValueError( f"Visualizer: { len( values ) } frame value(s) for the axes { axes }" )
        return values

    # ---- what is drawn -------------------------------------------------------------------------

    def add( self, obj, **kwargs ):
        """an object that draws itself: calls its `add_to_viz( viz, ... )`"""
        obj.add_to_viz( self, **kwargs )
        return self

    def add_points( self, positions, radius = 0.0, color = None, opacity = 1.0, frames = True, matrices = None, shared = False, fields = None, layer = None, view = None ):
        """`positions [ n, d ]`. `radius`, one or `[ n ]`: in the units of the positions; 0: a dot, whose size is set in the page. `matrices [ n, 2, 2 ]`, in 2D: ellipses, the images of the unit
        disc. `fields { name: [ n ] }`: values the page can colour the points by.

        As for all that is added: `shared`: in every frame, written once. `frames = False`: the camera does not go back to have it in the picture. `layer`: see `add_layer`. `view`: in that
        one only."""
        frame = self._frame( shared )
        first, n = self._add_positions( frame, positions, frames )
        if n == 0:
            return self
        if matrices is not None:
            matrices = np.asarray( matrices, np.float32 ).reshape( n, 4 )
            if np.ndim( radius ) == 0 and radius == 0:                 # the largest half-axis
                radius = np.linalg.norm( matrices.reshape( n, 2, 2 ), ord = 2, axis = ( 1, 2 ) )
        radius = np.full( n, radius, np.float32 ) if np.ndim( radius ) == 0 else np.asarray( radius, np.float32 ).reshape( -1 )
        fields = { str( k ): np.asarray( v, np.float32 ).reshape( -1 ) for k, v in ( fields or { } ).items() }
        for name, values in { "radius": radius, **fields }.items():
            if len( values ) != n:
                raise ValueError( f"{ name }: { len( values ) } values for { n } points" )
        frame.points.append( Points( np.arange( first, first + n ), radius, matrices, self._color( color, opacity ), fields, *self._place( layer, view ) ) )
        return self

    def add_edges( self, positions, edges = None, color = None, opacity = 1.0, closed = False, dashed = False, nb_dashes = 7, frames = True, shared = False, layer = None, view = None ):
        """`positions [ n, d ]`, `edges [ m, 2 ]` the two that each one joins; without it, each position is joined to the next one, and the last to the first when `closed`.
        `dashed`: each edge is cut in `nb_dashes` pieces, real ones, so that ParaView shows them too."""
        frame = self._frame( shared )
        first, n = self._add_positions( frame, positions, frames )
        if edges is None:
            index = np.stack( [ np.arange( n ), np.roll( np.arange( n ), -1 ) ], axis = 1 )[ : n if closed and n > 1 else max( n - 1, 0 ) ]
        else:
            index = np.asarray( edges, int ).reshape( -1, 2 )
        if len( index ) == 0:
            return self
        if dashed:
            return self.add_edges( *_dashes( np.asarray( positions, np.float32 ), index, nb_dashes ), color = color, opacity = opacity, frames = frames, shared = shared, layer = layer, view = view )
        frame.edges.append( Edges( index + first, self._color( color, opacity ), *self._place( layer, view ) ) )
        return self

    def add_faces( self, positions, faces, color = None, opacity = 1.0, frames = True, shared = False ):
        """`positions [ n, d ]`, `faces` the corners of each one, in order around it: lists of indices, of any lengths"""
        frame = self._frame( shared )
        first, _ = self._add_positions( frame, positions, frames )
        color = self._color( color, opacity )
        faces = [ f for f in faces if len( f ) > 2 ]
        if faces:
            frame.faces.append( Faces( np.concatenate( faces ).astype( int ) + first, np.array( [ len( f ) for f in faces ] ), color ) )
        return self

    def add_polytope( self, cut_directions, cut_offsets, color = None, opacity = 1.0, nb_dims = None, edges = True, shared = False ):
        """`{ x : cut_directions @ x <= cut_offsets }`: what must be given beyond dimension 3, where the page computes the slice of it that one looks at, and for a polytope without bounds, which is shown as far
        as the box of the scene ( see `note_bounds` ). `edges = False`: for the one who draws them."""
        directions = np.asarray( cut_directions, np.float32 )
        directions = directions.reshape( -1, directions.shape[ -1 ] )
        offsets = np.asarray( cut_offsets, np.float32 ).reshape( -1 )
        if len( directions ) != len( offsets ):
            raise ValueError( f"polytope: { len( directions ) } directions for { len( offsets ) } offsets" )
        self._note_dims( nb_dims or directions.shape[ 1 ] )
        self._frame( shared ).polytopes.append( Polytope( directions, offsets, self._color( color, opacity ), bool( edges ) ) )
        return self

    def note_bounds( self, positions ):
        """The camera must show these positions, though nothing is drawn there"""
        self._add_positions( self.frames[ -1 ], positions, True )
        return self

    def add_image( self, values, lo = None, hi = None, layer = None, opacity = 1.0, vmin = None, vmax = None, view = None, window = None, cmap = None ):
        """`values [ nx, ny ]`, `values[ i, j ]` in the i-th column along x and the j-th row along y, over the rectangle from `lo` to `hi`, under all the rest and in every frame; black at `vmin`, white at
        `vmax`, by default the values that leave 0.5 % out at each end. `cmap = "diverging"`: blue, white at the middle, red.

        `window = name`: in a window of that name, beside the scene. It shows the image of the frame, else the last one before."""
        values = np.asarray( values, np.float32 )
        if values.ndim != 2:
            raise ValueError( "add_image: values [ nx, ny ]" )
        if cmap not in ( None, "diverging" ):
            raise ValueError( 'add_image: cmap is None ( grey ) or "diverging"' )
        low, high = np.percentile( values, 0.5 ), np.percentile( values, 99.5 )
        if cmap and vmin is None and vmax is None:
            high = np.percentile( np.abs( values ), 99.5 ) or 1.0
            low  = -high
        between = low if vmin is None else float( vmin ), high if vmax is None else float( vmax )
        image = Image( values, None if lo is None else [ float( x ) for x in lo[ :2 ] ], None if hi is None else [ float( x ) for x in hi[ :2 ] ], between,
                       "coolwarm" if cmap else "grey", float( opacity ), *( ( None, None ) if window else self._place( layer, view ) ) )
        if window is None:
            self._note_dims( self.nb_dims or 2 )
            self.shared.images.append( image )
        else:
            self.frames[ -1 ].windows[ str( window ) ] = image
        return self

    def add_volume( self, values, lo = None, hi = None, view = None ):
        """`values [ nx, ny, nz ]` ( `[ nx, ny ]` in 2D ) on a grid of the box from `lo` to `hi`, -1 and 1 by default: the density the particles of `set_density` are compared with, seen like their sum. A
        frame shows its own, else the last one before."""
        values = np.asarray( values, np.float32 )
        if values.ndim not in ( 2, 3 ):
            raise ValueError( "add_volume: values [ nx, ny, nz ] ( [ nx, ny ] in 2D )" )
        self._note_dims( values.ndim )
        corners = [ np.broadcast_to( default if x is None else x, values.ndim ).astype( float ).tolist() for x, default in ( ( lo, -1 ), ( hi, 1 ) ) ]
        self.frames[ -1 ].volumes[ self._place( None, view )[ 1 ] ] = Image( values, *corners, None )
        return self

    def add_layer( self, name, visible = True, view = None ):
        """What is added with `layer = name` is shown and hidden together, from the panel of the page. `visible`: when the page opens"""
        self.layers[ self._place( name, view ) ] = bool( visible )
        return self

    def add_sources( self, kind, arrays, meta = None ):
        """What this frame can be computed again from: `kind` says what it is ( "sdot.power_diagram" ), `arrays` the numbers. Kept for the services of a page."""
        self.frames[ -1 ].sources = str( kind ), { k: np.asarray( v ) for k, v in arrays.items() }, dict( meta or { } )
        return self

    # ---- beside the scene, and how it is seen --------------------------------------------------

    def add_curve( self, name, y, x = None, log_y = False, color = None, visible = True ):
        """A curve beside the scene: `y`, at the places `x` of the first axis of the frames ( 0, 1, 2, ... by default ). The frame shown is marked on it, and a click goes to another one. The curves of the
        same `name` are in the same chart. `visible`: when the page opens; else its name is below, and a click brings it."""
        y = np.asarray( y, float ).reshape( -1 )
        x = np.arange( len( y ), dtype = float ) if x is None else np.asarray( x, float ).reshape( -1 )
        if len( x ) != len( y ):
            raise ValueError( f"add_curve: { len( x ) } abscissas for { len( y ) } values" )
        self.curves.append( dict( name = str( name ), x = x, y = y, log = bool( log_y ), color = None if color is None else pair( color ), visible = bool( visible ) ) )
        return self

    def clear_curves( self ):
        """no curve: with `store`, they are given again, whole, as they grow"""
        self.curves = [ ]
        return self

    def set_cut( self, corner = None, octant = "+++" ):
        """In 3D, a corner taken away, to see inside: what is beyond `corner` ( the middle of the scene by default ) on the side `octant`, one sign per axis."""
        if len( octant ) != 3 or set( octant ) - set( "+-" ):
            raise ValueError( 'set_cut: octant is three signs, like "+-+"' )
        corner = None if corner is None else [ float( v ) for v in np.ravel( corner ) ]
        if corner is not None and len( corner ) != 3:
            raise ValueError( "set_cut: corner is [ x, y, z ]" )
        self.cut = dict( corner = corner, octant = octant )
        return self

    def set_density( self, show = "cut", field = None, power = 1.0, vmax = None, outline = False, source = None, contours = None ):
        """The points that have a radius are particles of density `rho ( 1 - r² / R² )^power`, and the page shows the sum of them, pixel by pixel: in the plane or on the faces of the `"cut"`, or integrated
        along the lines of sight, `"through"`; `"spheres"`: the balls themselves.

        `field`: the one that is `rho`; 1 without it. `vmax`: the value of the brightest colour. `outline`: the circle of each particle over the sum. `source`: with a volume ( `add_volume` ), what is
        shown when the page opens: the `"particles"`, the `"volume"` or their `"difference"`; or a dict, one per view. `contours`: the values of the volume whose lines are drawn on the cut."""
        sources = list( source.values() ) if isinstance( source, dict ) else [ source ]
        if show not in ( "cut", "through", "spheres" ) or set( sources ) - { None, "particles", "volume", "difference" }:
            raise ValueError( 'set_density: show is "cut", "through" or "spheres"; source is "particles", "volume" or "difference"' )
        self.density = dict( show = show, field = field, power = float( power ), vmax = vmax, outline = bool( outline ), source = source, contours = contours )
        return self

    # ---- reading the scene ---------------------------------------------------------------------

    positions      = property( lambda self: Flat( self ).positions,          doc = "those of all the frames, `[ n, d ]`: what the indices below refer to" )
    polygons       = property( lambda self: Flat( self ).polygons(),         doc = "the faces, lists of indices" )
    edges          = property( lambda self: Flat( self ).edges(),            doc = "`[ m, 2 ]`" )
    points         = property( lambda self: Flat( self ).points(),           doc = "`[ k ]`" )
    point_radii    = property( lambda self: Flat( self ).point_radii() )
    point_matrices = property( lambda self: Flat( self ).point_matrices() )
    polygon_colors = property( lambda self: Flat( self ).polygon_colors(),   doc = "their ranks in `colors`" )
    edge_colors    = property( lambda self: Flat( self ).edge_colors() )
    point_colors   = property( lambda self: Flat( self ).point_colors() )
    polytopes      = property( lambda self: Flat( self ).polytopes(),        doc = "`[ ( directions, offsets, rgba, edges ), ... ]`" )
    colors         = property( lambda self: self.palette.light,              doc = "the distinct ones, `( r, g, b, a )`, those of a light page" )

    def frame( self, i ):
        """what is drawn in the frame `i`, what is shared first: a dict of `value` and of the arrays above"""
        return Flat( self ).frame( i )

    def bounds( self, pad_ratio = 1.0 ):
        """the box of what the camera must show, `[ [ lo, hi ] ] * d`, 5 % wider"""
        pools = [ f.pool for f in ( self.shared, *self.frames ) ]
        box = box_of( [ b for p in pools for b in p.framing ] ) or box_of( [ b for p in pools for b in p.blocks ] )
        if box is None:                       # polytopes alone: as far as their planes are
            far = [ np.abs( p.offsets ) / np.maximum( np.linalg.norm( p.directions, axis = 1 ), 1e-12 ) for f in ( self.shared, *self.frames ) for p in f.polytopes ]
            r   = max( [ 1.0, *( float( a.max() ) for a in far if len( a ) ) ] )
            box = np.full( self.nb_dims, -r ), np.full( self.nb_dims, r )
        lo, hi = box
        pad = 0.05 * max( float( ( hi - lo ).max() ), 1e-9 ) * pad_ratio
        return [ [ float( a - pad ), float( b + pad ) ] for a, b in zip( lo, hi ) ]

    # ---- outputs -------------------------------------------------------------------------------

    def write_view( self, path, **page ):
        """A directory that any HTTP server shows ( see `sviz` ); `sviz.show( path )` opens it. Returns the directory.

        `page`: options of `sviz.View`. `theme`: "dark", "light", or "auto", that of the page around it, else of the system. `compact = True`: less room, with the positions on two bytes.
        `modules_from`: the addresses where the page takes its JavaScript, instead of a copy in the directory, for a site of several views."""
        if self._writer is not None:
            raise ValueError( "Visualizer: with `store`, the view is written as the frames are made" )
        if self.nb_dims is None and not self.curves and not any( f.windows for f in self.frames ):
            raise ValueError( "Visualizer: nothing to display ( nothing was added )" )
        writer = self._writer_of( path, **page )
        for frame in self.frames:
            writer.write( frame )
        return writer.close()

    def write_html( self, filename, **page ):
        """`write_view`, in the directory `x.view` for `x.html`: a page is a directory now, with its data beside it"""
        return self.write_view( Path( filename ).with_suffix( ".view" ), **page )

    def write_vtk( self, filename, axes = ( 0, 1, 2 ), pvd = False ):
        """For ParaView: one `.vtu`, or one per frame and the `.pvd` that gathers them, which is what one opens ( `pvd = True`: also for a single frame ). `axes`: the three dimensions that are the
        geometry; the others are data of the points. Returns the path of what one opens."""
        from .vtk_writer import write_vtk
        return write_vtk( self, filename, axes = axes, pvd = pvd )

    def show( self, height = 500 ):
        """The page, at once: in the notebook, else in the browser. Returns the directory of the view."""
        import tempfile
        import sviz
        path = self.write_view( Path( tempfile.mkdtemp( prefix = "sdot_" ) ) / "scene.view" )
        sviz.show( path, height = height )
        return path

    def close( self ):
        """with `store`: the last frame is written, and nothing more will come"""
        if self._writer is not None and self.frames:
            self._write_frame()
            self._writer.close()
            self.nb_forgotten += len( self.frames )
            self.frames = [ ]
        return self

    # ---- inside --------------------------------------------------------------------------------

    def _frame( self, shared ):
        return self.shared if shared else self.frames[ -1 ]

    def _add_positions( self, frame, positions, frames ):
        self._note_dims( np.shape( positions )[ -1 ] )
        return frame.pool.add( positions, frames )

    def _note_dims( self, nb_dims ):
        nb_dims = int( nb_dims )
        if nb_dims < 2:
            raise ValueError( f"Visualizer: dimension { nb_dims } ( at least 2 expected )" )
        if self.nb_dims not in ( None, nb_dims ):
            raise ValueError( f"Visualizer: dimension { nb_dims } in a scene of dimension { self.nb_dims }" )
        self.nb_dims = nb_dims

    def _place( self, layer, view ):
        """`( layer, view )`, checked"""
        if view is not None and view not in self.views:
            raise ValueError( f"Visualizer: no view { view!r} ( `views`: { self.views } )" )
        place = None if layer is None else str( layer ), view
        if layer is not None:
            self.layers.setdefault( place, True )
        return place

    def _writer_of( self, path, following = False, **page ):
        from .ViewWriter import ViewWriter
        return ViewWriter( self, path, following, page )

    def _write_frame( self ):
        self._writer.write( self.frames[ -1 ] )


def _dashes( positions, edges, nb_dashes ):
    """`( positions, edges )` of the dashes, with a dash at both ends of each edge: they stay visible where they matter"""
    k = 2 * max( 1, int( nb_dashes ) ) - 1                 # dashes and gaps
    a, b = positions[ edges[ :, 0 ] ], positions[ edges[ :, 1 ] ]
    t = np.arange( k + 1, dtype = np.float32 ) / k
    cuts = a[ :, None ] + ( b - a )[ :, None ] * t[ None, :, None ]
    starts = np.arange( len( edges ) )[ :, None ] * ( k + 1 ) + np.arange( 0, k, 2 )
    return cuts.reshape( -1, positions.shape[ 1 ] ), np.stack( [ starts, starts + 1 ], axis = -1 ).reshape( -1, 2 )
