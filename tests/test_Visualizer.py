from errand import test


def said( path ):
    """( the journal of a view, by item: { name: [ ( at, state ), ... ] }, its items )"""
    import sviz
    record = sviz.Record( path )
    return record, { ( i.kind, i.name ): i for i in record.items }            # ( an instant: a tuple )


if test( "shared primitives are in every frame, stored once" ):
    import numpy as np
    from sdot.drawing.Visualizer import Visualizer
    square = np.array( [ [ 0, 0 ], [ 1, 0 ], [ 1, 1 ], [ 0, 1 ] ], float )
    v = Visualizer()
    v.add_points( square[ :2 ] )
    v.add_edges( square, closed = True, shared = True )                      # ( added in the first frame )
    v.new_frame()
    v.add_points( square )
    v.add_faces( square, [ [ 0, 1, 2, 3 ] ], shared = True )               # ( added in the second one )
    f0, f1 = v.frame( 0 ), v.frame( 1 )
    assert len( f0[ "points" ] ) == 2 and len( f1[ "points" ] ) == 4
    assert len( f0[ "edges" ] ) == len( f1[ "edges" ] ) == 4 and len( v.edges ) == 4
    assert len( f0[ "polygons" ] ) == len( f1[ "polygons" ] ) == 1 and len( v.polygons ) == 1
    assert np.allclose( v.positions[ f1[ "points" ] ], square ) and np.allclose( v.positions[ v.polygons[ 0 ] ], square )

if test( "ellipses: a matrix per point, their radius the largest half-axis" ):
    import numpy as np
    from sdot.drawing.Visualizer import Visualizer
    M = np.array( [ [ [ 0.3, 0.0 ], [ 0.0, 0.1 ] ], [ [ 0.1, 0.0 ], [ 0.2, 0.1 ] ] ] )
    v = Visualizer().add_points( np.zeros( ( 2, 2 ) ), matrices = M )
    v.add_points( np.ones( ( 1, 2 ) ), radius = 0.5 )
    fr = v.frame( 0 )
    assert np.allclose( fr[ "point_matrices" ], [ M[ 0 ].ravel(), M[ 1 ].ravel(), [ 0, 0, 0, 0 ] ] )
    assert np.allclose( fr[ "point_radii" ], [ 0.3, np.linalg.norm( M[ 1 ], 2 ), 0.5 ] )

if test( "the faces and the edges of an object share its positions; those that frame nothing do not count" ):
    import numpy as np
    from sdot.drawing.Visualizer import Visualizer
    p = np.array( [ [ 0, 0 ], [ 1, 0 ], [ 1, 1 ] ], float )
    v = Visualizer().add_faces( p, [ [ 0, 1, 2 ], [ 0, 1 ] ] ).add_edges( p, closed = True ).add_edges( 100 * p, frames = False )
    assert len( v.positions ) == 6 and len( v.polygons ) == 1 and len( v.edges ) == 5
    assert np.allclose( v.bounds( 0 ), [ [ 0, 1 ], [ 0, 1 ] ] )
    v.note_bounds( [ [ 3.0, 0.0 ] ] )
    assert np.allclose( v.bounds( 0 ), [ [ 0, 3 ], [ 0, 1 ] ] )

if test( "a view: few items, what a frame does not draw is empty, what is shared has no instant" ):
    import tempfile
    import numpy as np
    from sdot.drawing.Visualizer import Visualizer
    p = np.array( [ [ 0, 0 ], [ 1, 0 ], [ 1, 1 ], [ 0, 1 ] ], float )
    v = Visualizer( frame_axis = "step" )
    v.add_edges( p, closed = True, shared = True )
    for k in range( 3 ):
        if k:
            v.new_frame( 10 * k )
        v.add_points( p + k, color = "#ff0000" ).add_points( p, color = ( "#000", "#fff" ) ).add_points( p, radius = 0.1, fields = { "t": np.arange( 4 ) } )
        if k == 1:
            v.add_faces( p, [ [ 0, 1, 2, 3 ] ], opacity = 0.5 ).add_polytope( np.eye( 2 ), [ 1, 1 ] )
    record, items = said( v.write_view( tempfile.mkdtemp() + "/a.view" ) )
    count = lambda item, key: [ ( at[ 0 ], 0 if key not in s else len( record.array( s[ key ] ) ) ) for at, ( s, ) in item.states ]
    shared, = [ i for i in record.items if i.kind == "edges" ]
    assert len( shared.states ) == 1 and shared.states[ 0 ][ 0 ] is None
    dots, discs = [ i for i in record.items if i.kind == "cloud" ]
    assert count( dots, "position" ) == [ ( 0.0, 8 ), ( 10.0, 8 ), ( 20.0, 8 ) ] and count( discs, "radius" ) == [ ( 0.0, 4 ), ( 10.0, 4 ), ( 20.0, 4 ) ]
    state = dots.states[ 0 ][ 1 ][ 0 ]
    assert record.array( state[ "color" ] )[ [ 0, 4 ] ].tolist() == [ [ 255, 0, 0, 255 ], [ 0, 0, 0, 255 ] ] and record.array( state[ "dark" ] )[ 4 ].tolist() == [ 255 ] * 4
    assert count( items[ "faces", "faces" ], "corner" ) == [ ( 10.0, 4 ), ( 20.0, 0 ) ] and count( items[ "cells", "faces" ], "offset" ) == [ ( 10.0, 2 ), ( 20.0, 0 ) ]

if test( "layers, images, windows, curves, views" ):
    import tempfile
    import numpy as np
    from sdot.drawing.Visualizer import Visualizer
    v = Visualizer( views = [ "a", "b" ], layout = [ [ "a", "b" ], "loss" ] )
    v.add_layer( "under", visible = False )
    v.add_image( np.arange( 12.0 ).reshape( 3, 4 ), ( -1, -1 ), ( 1, 1 ), layer = "under" )
    v.add_edges( np.eye( 2 ), layer = "outline", view = "b" ).add_points( np.eye( 2 ) )
    v.add_image( np.eye( 3 ) - 0.5, window = "sinogram", cmap = "diverging" )
    v.add_curve( "loss", [ 1, 0.1 ], log_y = True ).add_curve( "loss", [ 2, 0.2 ], log_y = True, color = ( "#000", "#fff" ) ).add_curve( "aside", [ 1, 2 ], visible = False )
    path = v.write_view( tempfile.mkdtemp() + "/b.view" )
    record, items = said( path )
    import json
    journal = [ json.loads( l ) for l in open( path / "view.jsonl" ) ]
    windows = { l[ "title" ]: l for l in journal if "window" in l }
    assert list( windows ) == [ "a", "b", "sinogram", "loss", "aside" ] and windows[ "b" ][ "camera" ] == windows[ "a" ][ "id" ] and windows[ "aside" ][ "away" ]
    of = { l[ "name" ]: l for l in journal if "item" in l and l[ "item" ] != "line" }
    assert of[ "under" ][ "hidden" ] and of[ "outline" ][ "of" ] == windows[ "b" ][ "id" ] and "hidden" not in of[ "outline" ]
    assert { l[ "show" ] for l in journal if "show" in l } == { of[ "under" ][ "id" ], of[ "points" ][ "id" ] }          # in both views
    assert of[ "sinogram" ][ "map" ] == "coolwarm" and of[ "sinogram" ][ "between" ] == [ -0.5, 0.5 ]
    assert [ l.get( "color" ) for l in journal if l.get( "item" ) == "line" ] == [ None, "light-dark( #000000, #ffffff )", None ]

if test( "several axes, and a store written as it goes" ):
    import tempfile
    import numpy as np
    from sdot.drawing.Visualizer import Visualizer
    path = tempfile.mkdtemp() + "/c.view"
    v = Visualizer( frame_axis = ( "mass", "step" ), store = path, frame_value = ( 0.1, 0 ) )
    v.add_points( np.zeros( ( 3, 2 ) ) ).add_curve( "loss", [ 1 ] )
    v.new_frame( { "step": 5 } ).add_points( np.ones( ( 2, 2 ) ) ).clear_curves().add_curve( "loss", [ 1, 2 ] )
    record, items = said( path )                                             # ( the first frame is there, and only it )
    assert [ at for at, _ in items[ "cloud", "points" ].states ] == [ ( 0.1, 0.0 ) ]
    assert v.nb_frames == 2 and len( v.frames ) == 1
    v.close()
    record, items = said( path )
    assert [ at for at, _ in items[ "cloud", "points" ].states ] == [ ( 0.1, 0.0 ), ( 0.1, 5.0 ) ] and items[ "line", "" ].states[ 0 ][ 1 ][ 0 ][ "y" ] == [ 1, 2 ]
    assert v.nb_frames == 2

if test( "the density of a cloud against a volume, and the cut" ):
    import json, tempfile
    import numpy as np
    from sdot.drawing.Visualizer import Visualizer
    v = Visualizer().set_cut( [ 0, 0, 0 ], "+-+" ).set_density( "cut", field = "rho", source = "difference", contours = [ 0.5 ] )
    v.add_points( np.zeros( ( 2, 3 ) ), radius = 0.5, fields = { "rho": [ 1, 2 ] } ).add_volume( np.ones( ( 4, 4, 4 ) ) )
    journal = [ json.loads( l ) for l in open( v.write_view( tempfile.mkdtemp() + "/d.view" ) / "view.jsonl" ) ]
    scene, = [ l for l in journal if "window" in l ]
    assert ( scene[ "cut" ], scene[ "octant" ], scene[ "show" ], scene[ "source" ] ) == ( [ 0, 0, 0 ], "+-+", "cut", "difference" )
    cloud, volume = [ l for l in journal if "item" in l ]
    assert cloud[ "density" ] == "rho" and volume[ "levels" ] == [ 0.5 ] and volume[ "corners" ] == [ [ -1, -1, -1 ], [ 1, 1, 1 ] ]

if test( "what cannot be drawn is refused" ):
    import numpy as np
    from sdot.drawing.Visualizer import Visualizer
    def refused( what, *words ):
        try:
            what()
        except ValueError as e:
            return all( w in str( e ) for w in words )
        return False
    v = Visualizer().add_points( np.zeros( ( 2, 2 ) ) )
    assert refused( lambda: v.add_points( np.zeros( ( 2, 3 ) ) ), "dimension 3" ) and refused( lambda: v.add_points( np.zeros( ( 2, 2 ) ), radius = [ 1 ] ), "radius" )
    assert refused( lambda: v.add_edges( np.zeros( ( 2, 2 ) ), view = "x" ), "no view" ) and refused( lambda: v.new_frame( { "x": 1 } ), "unknown frame axes" )
    assert refused( lambda: Visualizer().write_view( "/tmp/never.view" ), "nothing" )

if test( "a background of one colour decides the theme, the curves of a solver" ):
    import tempfile
    from sdot.drawing.Visualizer import Visualizer
    from sdot.drawing.convergence import write_convergence
    out = tempfile.mkdtemp()
    theme = lambda background, **page: open( Visualizer( background = background ).add_points( [ [ 0, 0 ] ] ).write_view( out + "/e.view", **page ) / "index.html" ).read().split( '"theme": "' )[ 1 ].split( '"' )[ 0 ]
    assert [ theme( b ) for b in ( None, "#fff", "#101010", ( "#fff", "#000" ) ) ] == [ "auto", "light", "dark", "auto" ] and theme( "#fff", theme = "dark" ) == "dark"
    record, items = said( write_convergence( { "a": [ 1, 0.1 ], "b": [ ( 2, 1 ), ( 5, 0.1 ) ] }, out + "/f.view" ) )
    assert items[ "line", "b" ].states[ 0 ][ 1 ][ 0 ] == { "x": [ 2, 5 ], "y": [ 1, 0.1 ] }
