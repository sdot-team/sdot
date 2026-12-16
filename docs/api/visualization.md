<!-- written by scripts/api_docs.py from the docstrings: do not edit -->

# API — Visualization

Pages to look at what was computed ( `show`, `write_view` of the objects use them ).

::: v-pre

## `Visualizer`

```python
Visualizer(title='sdot', background=None, frame_axis='time', playable=True, fps=5.0, frame_value=0.0, depth_colors=False, smooth=False, face_opacity=1.0, field=None, views=None, layout=None, store=None, page=None)
```

A scene: what is drawn, frame by frame.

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

| Attribute | |
|---|---|
| `colors` | the distinct ones, `( r, g, b, a )`, those of a light page |
| `edges` | `[ m, 2 ]` |
| `points` | `[ k ]` |
| `polygon_colors` | their ranks in `colors` |
| `polygons` | the faces, lists of indices |
| `polytopes` | `[ ( directions, offsets, rgba, edges ), ... ]` |
| `positions` | those of all the frames, `[ n, d ]`: what the indices below refer to |

### `.add(obj, **kwargs)`

an object that draws itself: calls its `add_to_viz( viz, ... )`

### `.add_curve(name, y, x=None, log_y=False, color=None, visible=True)`

A curve beside the scene: `y`, at the places `x` of the first axis of the frames ( 0, 1, 2, ... by default ). The frame shown is marked on it, and a click goes to another one. The curves of the
same `name` are in the same chart. `visible`: when the page opens; else its name is below, and a click brings it.

### `.add_edges(positions, edges=None, color=None, opacity=1.0, closed=False, dashed=False, nb_dashes=7, frames=True, shared=False, layer=None, view=None)`

`positions [ n, d ]`, `edges [ m, 2 ]` the two that each one joins; without it, each position is joined to the next one, and the last to the first when `closed`.
`dashed`: each edge is cut in `nb_dashes` pieces, real ones, so that ParaView shows them too.

### `.add_faces(positions, faces, color=None, opacity=1.0, frames=True, shared=False)`

`positions [ n, d ]`, `faces` the corners of each one, in order around it: lists of indices, of any lengths

### `.add_image(values, lo=None, hi=None, layer=None, opacity=1.0, vmin=None, vmax=None, view=None, window=None, cmap=None)`

`values [ nx, ny ]`, `values[ i, j ]` in the i-th column along x and the j-th row along y, over the rectangle from `lo` to `hi`, under all the rest and in every frame; black at `vmin`, white at
`vmax`, by default the values that leave 0.5 % out at each end. `cmap = "diverging"`: blue, white at the middle, red.

`window = name`: in a window of that name, beside the scene. It shows the image of the frame, else the last one before.

### `.add_layer(name, visible=True, view=None)`

What is added with `layer = name` is shown and hidden together, from the panel of the page. `visible`: when the page opens

### `.add_points(positions, radius=0.0, color=None, opacity=1.0, frames=True, matrices=None, shared=False, fields=None, layer=None, view=None)`

`positions [ n, d ]`. `radius`, one or `[ n ]`: in the units of the positions; 0: a dot, whose size is set in the page. `matrices [ n, 2, 2 ]`, in 2D: ellipses, the images of the unit
disc. `fields { name: [ n ] }`: values the page can colour the points by.

As for all that is added: `shared`: in every frame, written once. `frames = False`: the camera does not go back to have it in the picture. `layer`: see `add_layer`. `view`: in that
one only.

### `.add_polytope(cut_directions, cut_offsets, color=None, opacity=1.0, nb_dims=None, edges=True, shared=False)`

`{ x : cut_directions @ x <= cut_offsets }`: what must be given beyond dimension 3, where the page computes the slice of it that one looks at, and for a polytope without bounds, which is shown as far
as the box of the scene ( see `note_bounds` ). `edges = False`: for the one who draws them.

### `.add_sources(kind, arrays, meta=None)`

What this frame can be computed again from: `kind` says what it is ( "sdot.power_diagram" ), `arrays` the numbers. Kept for the services of a page.

### `.add_volume(values, lo=None, hi=None, view=None)`

`values [ nx, ny, nz ]` ( `[ nx, ny ]` in 2D ) on a grid of the box from `lo` to `hi`, -1 and 1 by default: the density the particles of `set_density` are compared with, seen like their sum. A
frame shows its own, else the last one before.

### `.bounds(pad_ratio=1.0)`

the box of what the camera must show, `[ [ lo, hi ] ] * d`, 5 % wider

### `.clear_curves()`

no curve: with `store`, they are given again, whole, as they grow

### `.close()`

with `store`: the last frame is written, and nothing more will come

### `.color_at(index)`

The colour number `index` of the scale: that of an object that has a number of its own, such as the cell of a dirac. It depends on nothing else, so that the cell keeps it from
one frame to the next, whatever happens to the others.

### `.darker(color, factor=0.72)`

the same hue, darkened: that of the edges of a face

### `.frame(i)`

what is drawn in the frame `i`, what is shared first: a dict of `value` and of the arrays above

### `.new_frame(value=None)`

What is added from now on belongs to another frame, a complete state that shares nothing with the others, except what is `shared`.

`value`: where it is on the axis, its rank by default. With several axes, one value per axis, or a dict of those that change: `{ "iteration": 3 }`. The numbers of the colours start again from
0, so that what is drawn at the same rank has the same colour in every frame.

### `.next_color()`

the one that an `add_*` without `color` would take, without taking it

### `.note_bounds(positions)`

The camera must show these positions, though nothing is drawn there

### `.reserve_colors(nb=1)`

Takes `nb` colours that follow each other, and returns the number of the first one. For an object made of several, which colours each part by its rank: a part that is not drawn does
not shift the others.

### `.set_cut(corner=None, octant='+++')`

In 3D, a corner taken away, to see inside: what is beyond `corner` ( the middle of the scene by default ) on the side `octant`, one sign per axis.

### `.set_density(show='cut', field=None, power=1.0, vmax=None, outline=False, source=None, contours=None)`

The points that have a radius are particles of density `rho ( 1 - r² / R² )^power`, and the page shows the sum of them, pixel by pixel: in the plane or on the faces of the `"cut"`, or integrated
along the lines of sight, `"through"`; `"spheres"`: the balls themselves.

`field`: the one that is `rho`; 1 without it. `vmax`: the value of the brightest colour. `outline`: the circle of each particle over the sum. `source`: with a volume ( `add_volume` ), what is
shown when the page opens: the `"particles"`, the `"volume"` or their `"difference"`; or a dict, one per view. `contours`: the values of the volume whose lines are drawn on the cut.

### `.show(height=500)`

The page, at once: in the notebook, else in the browser. Returns the directory of the view.

### `.take_color()`

Takes one colour: for an object that draws several things in the same

### `.write_html(filename, **page)`

`write_view`, in the directory `x.view` for `x.html`: a page is a directory now, with its data beside it

### `.write_view(path, **page)`

A directory that any HTTP server shows ( see `sviz` ); `sviz.show( path )` opens it. Returns the directory.

`page`: options of `sviz.View`. `theme`: "dark", "light", or "auto", that of the page around it, else of the system. `compact = True`: less room, with the positions on two bytes.
`modules_from`: the addresses where the page takes its JavaScript, instead of a copy in the directory, for a site of several views.

### `.write_vtk(filename, axes=(0, 1, 2), pvd=False)`

For ParaView: one `.vtu`, or one per frame and the `.pvd` that gathers them, which is what one opens ( `pvd = True`: also for a single frame ). `axes`: the three dimensions that are the
geometry; the others are data of the points. Returns the path of what one opens.

## `write_convergence`

```python
write_convergence(series, path, title='convergence', xlabel='iteration', ylabel='residual', log_y=True, **page)
```

`series`: `{ name: [ y0, y1, ... ] }`, or `{ name: [ ( x0, y0 ), ... ] }` when the steps do not follow each other. Writes a directory that any HTTP server shows, and returns it. `page`: see `Visualizer.write_view`.

On a log scale, the slope says how it converges: a line for a descent, a line that dives for Newton.

:::
