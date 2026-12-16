# The Visualizer

Plans, power diagrams, cells, cell complexes and some distributions can draw themselves. `sdot.Visualizer` collects what they draw, with your own points, edges, faces and polytopes, in one **scene**. A scene goes out as a **page** (a directory written by `sviz`, that any HTTP server shows), or as **ParaView** files.

This page goes through the usual cases. The figures are written by [`visualizer_figures.py`](https://github.com/sdot-team/sdot/blob/main/docs/guide/visualizer_figures.py), the way the page tells it. The full list of arguments is in the [API reference](../api/visualization).

## The page

Over each window, its title, then its color scales, or the names of its curves:

- **a click on the title** opens the panel, where everything that can be set is: at its top, what the window shows; then the window itself (large, floating, duplicated, put away); then how it shows it: what is drawn or hidden, the colors, the cut, the light, the projection, and at last what can be saved (PNG, GIF or WebM along the frames, SVG and CSV for a curve).

At the bottom right of the page, two icons for all the windows:

- **the windows**: which ones are shown, the layout of the start, and the whole page saved as it is arranged (PNG, GIF or WebM along the frames). A number says how many are hidden;
- **the navigation switch**, the four-arrow icon: whether the wheel, the pinch and the fingers are for the view or for the page around it. A view alone in its page starts with it on, a view in a frame, as below, with it off.

A drag turns a 3D scene and moves a 2D one, whatever the switch says; with Shift or the right button it moves both, and a double click shows the whole. With the switch on, the wheel moves, a pinch or Ctrl + wheel gets closer. **The frames** have a slider below the windows, one per axis. A **color scale** moves from the title to where one wants over the scene, and a click on it opens its settings. With several windows, each one moves by its title: the others take the room it leaves, and a frame shows where it would go, beside one of them, beside several, all along the page, or in the place of another one; Escape puts it back. The gap between two windows sets their sizes. The browser remembers it.

## Looking at one object

Every object that draws itself has the same four methods:

```python
p = sdot.plan( f, g )

p.show()                       # in the notebook, otherwise in the browser
p.write_view( "plan.view" )    # the page, a directory
p.write_pvd( "plan.pvd" )      # ParaView: a .pvd and its .vtu
viz = p.to_viz()               # the Visualizer itself, to add more to it
```

Their keyword arguments go to the object's `add_to_viz`, which says what it can draw. For a plan: `transport = True` adds a segment from each seed to the barycenter of its cell, `seeds = False` hides the seeds, `opacity` sets that of the cells, `weights` draws the diagram at other weights than the fitted ones:

```python
p.write_view( "plan.view", title = "A plan and its transport", transport = True, opacity = 0.5 )
```

<SceneView src="/guide/visualizer-plan.view" title="A plan and its transport" />

What each object accepts:

| object | its options |
|---|---|
| `SdotPlanNd` (`sdot.plan`) | `transport`, `seeds`, `weights`, `target`, and those of `PowerDiagram` |
| `PowerDiagram` | `seeds`, `seed_color`, `support_only`, `domain`, the copies of a periodicity (`nb_periodicity_rings`, ...), and those of `Cell` |
| `Cell` (`pd.cells`) | `color`, `opacity`, `faces`, `edges`, `points`, `edge_opacity` |
| `Faces` of a `CellComplex` | `ids` (which faces), `color`, `edge_color`, `faces`, `edges` |
| `SumOfDiracs`, `SumOfGaussians` | `color` (their positions, their centers) |

## Several objects in one scene

To compare, highlight or annotate, build the `Visualizer` and add things to it one by one. `viz.add( obj, ... )` takes the same options as above, and the `add_*` methods take your own geometry in world coordinates:

| | |
|---|---|
| `add_points( x, radius = 0 )` | points `[ n, d ]`; a radius `0` is a Dirac, a dot whose size is set in the panel |
| `add_edges( x, edges )` | segments `[ m, 2 ]` of indices into `x`, or `None` for a polyline (`closed` for a loop); `dashed` |
| `add_faces( x, faces )` | polygons, as lists of indices of any length |
| `add_polytope( dirs, offs )` | the polytope $\{ x : \mathrm{dirs}_i \cdot x \le \mathrm{offs}_i \}$, bounded or not, in any dimension |

Below, the cells of a plan are faded, one cell and its neighbors (from the [cell complex](./cell-complex)) are highlighted, and the 8 seeds that are the farthest from the barycenter of their cell are drawn in red, with a dashed segment to it:

```python
viz = sdot.Visualizer( title = "One scene, several objects" )
viz.add( p, opacity = 0.15, seeds = False )                     # the cells, faded
cx = p.power_diagram().cell_complex()
cx.cells.add_to_viz( viz, ids = neighbors, color = ( "#c8c8c8", "#606060" ) )  # the neighbors of cell i, one color per theme
cx.cells.add_to_viz( viz, ids = [ i ], color = "#4e79a7" )      # cell i
viz.add_points( x[ ~far ], color = "#000000" )
viz.add_points( x[ far ], color = "#d62728" )
viz.add_edges( np.concatenate( [ x[ far ], bar[ far ] ] ), segments, color = "#d62728", dashed = True )
viz.write_view( "scene.view" )
```

<SceneView src="/guide/visualizer-scene.view" title="One scene, several objects" />

The **dimension** is not declared: it is read from the positions, and everything in a scene must agree on it.

**Colors** are `"#rrggbb"` strings or `( r, g, b )` tuples in $[ 0, 1 ]$. A pair `( light, dark )` gives one color per theme: the page follows the theme of the site that shows it in a frame, or of the system. Without a color, a primitive takes the next one on the scale of the scene. The cells of a diagram take the color of the rank of their seed: cell $i$ has `viz.color_at( i )` whatever was drawn before it, so the same seed keeps the same color in a comparison or an animation. For one object that draws several primitives with the same color, take it once with `viz.take_color()`.

`background` sets the background color (also per theme), `face_opacity` the starting value of the opacity of the faces.

## Replaying a descent

`viz.new_frame( value )` opens a **frame**: what is added afterwards belongs to it. Each frame is a complete state, independent of the others, so cells can appear, vanish or change shape from one to the next. The page gets a slider below the windows, one per frame axis, with a button that plays it; the arrows of the keyboard step through it.

To replay an algorithm, record its states in a callback, then draw one frame per state. Here, the power diagrams of the Lloyd iterations of [`sdot.quantization`](../examples/lloyd-quantization):

```python
frames = []
sdot.quantization( target, 200, callback = lambda it, pos, plan: frames.append( plan.power_diagram() ) )

viz = sdot.Visualizer( title = "Lloyd, iteration by iteration", frame_axis = "iteration", fps = 4 )
for it, pd in enumerate( frames ):
    if it:
        viz.new_frame( it )    # the first frame exists from the start
    viz.add( pd, opacity = 0.35 )
viz.write_view( "descent.view" )
```

<SceneView src="/guide/visualizer-descent.view" title="Lloyd, iteration by iteration" />

Some options for animations:

- `frame_axis` names the axis ("time" by default), and `value` is the abscissa of the frame on it: an iteration, an instant, a parameter. `fps` sets the speed.
- With `smooth = True`, the points of a frame glide to those of the next one, matched by rank when there are as many: the Diracs of a transport or of a descent then move instead of jumping.
- The same array is written once, whatever the number of frames that use it, and the page only loads the frames one looks at. A view still weighs what its frames hold: keep one frame out of several for a long descent (`np.geomspace` spacing suits Lloyd, which moves a lot at first).
- Colors are numbered again from zero at each frame, so what is drawn at the same rank in each frame keeps its color.

### Curves beside the frames

`viz.add_curve( name, y, x = None, log_y = False )` draws a curve in a window beside the scene: a loss, a metric, anything that has one value per step. `x` is in the unit of the frame axis (the `value` of `new_frame`), so a curve may have a sample at every iteration while the scene keeps one frame out of ten. The displayed frame is marked on each chart, and a click in a chart goes to the nearest frame. Curves with the same `name` share a chart; with `visible = False`, the chart is put away when the page opens, its name below the windows brings it back.

```python
viz.add_curve( "loss", losses, log_y = True )                  # one value per iteration
viz.add_curve( "mean move", moves, x = recorded_iterations )   # or explicit abscissas
```

## A sweep over several parameters

With a tuple for `frame_axis`, the frames form a grid over several parameters, and each axis gets its own slider. `new_frame` takes one value per axis, or a dict that names only the axes that change. `playable` says which axes have a play button: a sweep over a parameter is read by moving its slider, a time by playing it.

```python
viz = sdot.Visualizer( title = "Two parameters", frame_axis = ( "sigma", "center" ), playable = ( False, True ) )
for s in ( 0.08, 0.12, 0.18, 0.25 ):
    for c in np.linspace( 0.3, 0.7, 5 ):
        viz.new_frame( ( s, c ) )        # ( except for the first one )
        g = sdot.SumOfGaussians( np.array( [ [ c, 0.5 ] ] ), sigmas = np.array( [ s ] ) )
        viz.add( sdot.plan( sdot.SumOfDiracs( x ), g ), opacity = 0.4 )
```

<SceneView src="/guide/visualizer-sweep.view" title="Two parameters" />

A combination that is missing from the grid shows the nearest frame.

## Point clouds and cells in 3D

In 3D the view turns freely around what is at the center of the screen, and zooms on the point under the cursor. A few things help to read a scene in depth:

- `depth_colors = True` colors the points by their depth in the view (warm in front, cool behind), recomputed as the view turns. It is what a cloud of Diracs needs: without it, it is a flat blot.
- **Hidden edges** are pale; the panel removes them, or shows them like the others.
- `viz.set_cut()` takes a corner of the scene away, to see inside.
- The panel switches between the perspective and the orthographic projections, shows or hides the faces, the edges and the points, and sets the size of the points.

Below, the Diracs of a Lloyd quantization of three gaussians, colored by depth, and the cells of the six nearest to their center, as wireframes:

```python
viz = sdot.Visualizer( title = "A cloud in 3D", depth_colors = True )
viz.add_points( x )
cx = p.power_diagram().cell_complex()
cx.cells.add_to_viz( viz, ids = near, faces = False, edge_color = ( "#000000", "#ffffff" ) )
```

<SceneView src="/guide/visualizer-cloud-3d.view" title="A cloud in 3D" />

## Beyond 3D: slices

In dimension 4 and more, the panel chooses the 3 displayed coordinates and fixes the others with sliders. Polytopes are truly **cut** by this affine 3-space: the slice of a cell is again a polytope, whose vertices are enumerated in the browser at each move of a slider. Points and meshes are projected.

The cells of a diagram are sent as polytopes, so nothing changes on the Python side:

```python
pd = sdot.PowerDiagram( rng.random( ( 16, 4 ) ), boundaries = sdot.box_half_spaces( [ 0 ] * 4, [ 1 ] * 4 ) )
pd.write_view( "slice-4d.view", opacity = 0.3 )
```

<SceneView src="/guide/visualizer-slice-4d.view" title="A slice of a 4D diagram" />

`add_polytope( dirs, offs )` is also the way to draw an **unbounded** polytope, in any dimension: the page clips it with the box of the scene. That box is computed from the vertices drawn; `viz.note_bounds( x )` extends it without drawing anything.

## Convergence curves

`sdot.write_convergence` writes a page of curves (log scale by default), one per series, with an implicit abscissa or explicit `( x, y )` pairs:

```python
history = []
sdot.quantization( target, 300, tol = 3e-3, callback = lambda it, pos, plan: history.append( np.asarray( pos ) ) )
moves = [ np.sqrt( ( ( b - a ) ** 2 ).sum( axis = 1 ).mean() ) for a, b in zip( history, history[ 1: ] ) ]
sdot.write_convergence( { "300 diracs": moves }, "convergence.view", ylabel = "root mean square move" )
```

<SceneView src="/guide/visualizer-convergence.view" title="Lloyd: how much the diracs move" height="50vh" min-height="320px" />

## A long run, seen while it runs

With `store = path`, the view is written as the frames are made, and each frame leaves the memory when the next one begins. The page follows it:

```python
viz = sdot.Visualizer( title = "A descent", frame_axis = "iteration", store = "descent.view" )
for it in range( 10000 ):
    ...
    if it:
        viz.new_frame( it )
    viz.add_points( x )
    viz.clear_curves().add_curve( "loss", losses )      # the curves are given whole, as they grow
viz.close()
```

## In a notebook, a web page, ParaView

**Notebooks** (Jupyter, VS Code): `obj.show( height = 500 )` displays the page in the notebook. It is served by the kernel, so the browser must be on the same machine.

**Elsewhere**, `show()` opens the browser. A page reads its data beside it, so it needs a server, even on one's own machine: `python -m sviz show plan.view` is one, and opens the view; so does `errand open plan.view`.

**Web pages**: the directory can be put on any site as it is, and shown in a frame, as in this documentation. `write_view( path, modules_from = [ "../../sviz/" ] )` takes the JavaScript from a place that several views share, which `sviz.View.copy_modules` fills; `compact = True` makes the data smaller.

```html
<iframe src="plan.view/index.html" style="width: 100%; height: 60vh; border: 0"></iframe>
```

`?theme=light` or `?theme=dark` in the address sets the theme; by default it is that of the page around (of the same site), or of the system.

**ParaView**: `write_vtk( "scene.vtu" )` writes one `.vtu` (compressed binary XML), or one per frame and a `.pvd` that gathers them with their abscissa: open the `.pvd`. `axes` chooses the 3 coordinates written as geometry; in dimension 4 and more, the others go out as point data, for ParaView to slice on.
