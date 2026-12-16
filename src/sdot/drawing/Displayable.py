"""What everything that draws itself can do. A class with an `add_to_viz( viz, **kwargs )` ( `Cell`, `PowerDiagram`, `SdotPlanNd`, ... ) inherits it:

    obj.show()                             # in the notebook, else in the browser
    obj.write_view( "diagram.view" )       # the page: a directory that any HTTP server shows
    obj.write_pvd ( "diagram.pvd"  )       # ParaView: a `.pvd` and its `.vtu`
    obj.write_vtk ( "diagram.vtu"  )       # ParaView: the `.vtu` alone
    viz = obj.to_viz()                     # the `Visualizer`, to add other things to it

`kwargs` go to `add_to_viz`: `obj.show( opacity = 0.5 )`. For several objects in one scene, or the states of a descent, build the `Visualizer` and use `viz.add( obj, ... )`.
"""


class Displayable:
    def to_viz( self, viz = None, title = None, **kwargs ):
        """A `Visualizer` with this object in it: `viz`, or a new one called `title`"""
        from .Visualizer import Visualizer

        return ( Visualizer( title = title or type( self ).__name__ ) if viz is None else viz ).add( self, **kwargs )

    def show( self, title = None, height = 500, **kwargs ):
        """The page of this object, at once: in the notebook, in a frame of `height` pixels, else in the browser. Returns the directory of the view."""
        return self.to_viz( title = title, **kwargs ).show( height = height )

    def write_view( self, path, title = None, page = None, **kwargs ):
        """Writes the page of this object, a directory. `page`: the options of `Visualizer.write_view`, as a dict. Returns the directory."""
        return self.to_viz( title = title, **kwargs ).write_view( path, **( page or { } ) )

    def write_html( self, filename, title = None, **kwargs ):
        """`write_view`, in the directory `x.view` for `x.html`"""
        return self.to_viz( title = title, **kwargs ).write_html( filename )

    def write_vtk( self, filename, title = None, axes = ( 0, 1, 2 ), **kwargs ):
        """Writes this object for ParaView, as a `.vtu`. Returns its path."""
        return self.to_viz( title = title, **kwargs ).write_vtk( filename, axes = axes )

    def write_pvd( self, filename, title = None, axes = ( 0, 1, 2 ), **kwargs ):
        """Writes this object for ParaView, as a `.pvd` and the `.vtu` it names. Returns the path of the `.pvd`."""
        return self.to_viz( title = title, **kwargs ).write_vtk( filename, axes = axes, pvd = True )
