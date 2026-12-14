<!-- written by scripts/api_docs.py from the docstrings: do not edit -->

# API — Distributions

The sources ( diracs ) and the targets ( densities ). See [Guide: Distributions](/guide/distributions/).

::: v-pre

## `SumOfDiracs`

```python
SumOfDiracs(positions, weights=None, target_mass=1.0, **kwargs)
```

Sum of weighted Dirac point masses.

| Attribute | |
|---|---|
| `domain` | The support as half-spaces `( directions, offsets )`, or `None`. `periodicity = target.domain` pairs its opposite facets. |
| `mass` | The total mass of the distribution ( 1 once normalized: the solvers normalize the distributions they are given ). |

### `.add_to_viz(viz, color='#d62728', **kwargs)`

The diracs, as points.

### `.bounding_half_spaces()`

The support of the distribution as half-spaces `( directions, offsets )`, or `None` when it is not bounded.

## `SumOfDiracs1d`

```python
SumOfDiracs1d(positions, weights=None, **kwargs)
```

Diracs on a line: `positions` `[ n ]` ( and not `[ n, 1 ]` ), of masses `weights` `[ n ]` ( all equal by
default ). `SumOfDiracs( positions[ :, None ] )` describes the same measure.

| Attribute | |
|---|---|
| `domain` | The support as half-spaces `( directions, offsets )`, or `None`. `periodicity = target.domain` pairs its opposite facets. |
| `mass` | The total mass of the distribution ( 1 once normalized: the solvers normalize the distributions they are given ). |

### `.add_to_viz(viz, **kwargs)`

What this distribution shows of itself in a `Visualizer` -- NOTHING by default; a
subclass draws what is meaningful for it ( the centres of the gaussians, ... ) and grows
with the needs. Called by `SdotPlanNd.add_to_viz` for the target density.

### `.bounding_half_spaces()`

The support of the distribution as half-spaces `( directions, offsets )`, or `None` when it is not bounded.

## `SumOfDiracsOnAGrid`

```python
SumOfDiracsOnAGrid(shape, weights=None, frame=None, cell_frame=None, origin=None, target_mass=1.0, **kwargs)
```

Sum of weighted diracs at the CENTRES of the cells of a regular grid: no coordinates are stored, only the grid.

The dirac of multi-index `k` ( C order: the first axis the slowest, that of `weights` ) is at
`origin + frame^T ( k + 1/2 )`, the rows of the FIELD `frame` being the edges of ONE cell -- the convention of `Image`:
`SumOfDiracsOnAGrid( shape )` puts a dirac at the centre of each pixel of an `Image` of that shape.

What the constructor takes is said for the WHOLE grid, as for `Image`: by default the grid fits in the unit square
( cube... ) at `origin`, its longest side of length 1, the proportions kept. `frame` gives the edges of the whole grid
( rows, or their lengths for an axis-aligned grid ), `cell_frame` those of one cell ( the field ).

It does all a `SumOfDiracs` does, except move its diracs. The 2D and 3D solver on the CPU takes a path of its own for a
grid ( `PowerDiagram_Grid`: no positions are made ); the others read `positions`, computed when they are asked for.

| Attribute | |
|---|---|
| `domain` | The support as half-spaces `( directions, offsets )`, or `None`. `periodicity = target.domain` pairs its opposite facets. |
| `grid` | `( origin, cell_frame, shape )` on the host |
| `mass` | The total mass of the distribution ( 1 once normalized: the solvers normalize the distributions they are given ). |
| `positions` | the positions of the diracs, `[ nb_diracs, d ]`, COMPUTED ( in the framework of the frame ) -- for what asks for them |
| `shape` | the number of cells along each axis |

### `.add_to_viz(viz, color='#d62728', **kwargs)`

The diracs, as points.

### `.as_sum_of_diracs()`

the same diracs, as a `SumOfDiracs` ( positions computed )

### `.bounding_half_spaces()`

The support of the distribution as half-spaces `( directions, offsets )`, or `None` when it is not bounded.

### `.normalized_version(nb_dims=None)`

the same grid, its weights scaled to `target_mass` -- still a grid: no positions are made. In 1D, the diracs on their
positions: `SdotPlan1d` has no path of its own for a grid

## `ProjectedSumOfDiracs`

```python
ProjectedSumOfDiracs(points, normal, weights=None, target_mass=1.0, proj_dims=2, **kwargs)
```

1D diracs that are the projections of shared points on a direction per item of a batch -- e.g. one per angle of a
tomography: `points` `[ n, proj_dim ]`, `normal` `[ proj_dim ]` per item, `weights` `[ n ]` the masses. The projected
positions are computed on the fly, never stored.

| Attribute | |
|---|---|
| `domain` | The support as half-spaces `( directions, offsets )`, or `None`. `periodicity = target.domain` pairs its opposite facets. |
| `mass` | The total mass of the distribution ( 1 once normalized: the solvers normalize the distributions they are given ). |

### `.add_to_viz(viz, **kwargs)`

What this distribution shows of itself in a `Visualizer` -- NOTHING by default; a
subclass draws what is meaningful for it ( the centres of the gaussians, ... ) and grows
with the needs. Called by `SdotPlanNd.add_to_viz` for the target density.

### `.bounding_half_spaces()`

The support of the distribution as half-spaces `( directions, offsets )`, or `None` when it is not bounded.

## `ProjectedSumOfTents`

```python
ProjectedSumOfTents(points, half_widths, normal, weights=None, target_mass=1.0, proj_dims=2, **kwargs)
```

1D TENTS that are the projections of shared points on a direction per item of a batch -- e.g. one per angle of a
tomography: `points` `[ n, proj_dim ]`, `half_widths` `[ n ]`, `weights` `[ n ]` the masses, `normal` `[ proj_dim ]` per
item. Tent i on the line has the density weights_i ( 1 - |y - s_i| / w_i )_+ / w_i, s_i = points_i . normal,
w_i = half_widths_i. A continuous distribution: its transport against an `Image` ( `ContinuousOtPlan1d` ) is differentiable,
with no kink when two tents cross -- what diracs lack.

| Attribute | |
|---|---|
| `domain` | The support as half-spaces `( directions, offsets )`, or `None`. `periodicity = target.domain` pairs its opposite facets. |
| `mass` | The total mass of the distribution ( 1 once normalized: the solvers normalize the distributions they are given ). |

### `.add_to_viz(viz, **kwargs)`

What this distribution shows of itself in a `Visualizer` -- NOTHING by default; a
subclass draws what is meaningful for it ( the centres of the gaussians, ... ) and grows
with the needs. Called by `SdotPlanNd.add_to_viz` for the target density.

### `.bounding_half_spaces()`

The support of the distribution as half-spaces `( directions, offsets )`, or `None` when it is not bounded.

## `ProjectedSumOfAnisotropicTents`

```python
ProjectedSumOfAnisotropicTents(points, matrices, normal, weights=None, target_mass=1.0, proj_dims=2, **kwargs)
```

1D TENTS of different widths at different directions: the projections of ELLIPTIC objects. Like `ProjectedSumOfTents`, with a
matrix `matrices[ i ]` `[ proj_dim, proj_dim ]` per tent instead of a half-width: tent i on the line of direction `normal` is
centered at s_i = points_i . normal, with the half-width w_i = | matrices_i^T normal |, so that an isotropic tent is
`matrices_i = w_i * identity`. It is what an object whose shape is the image of a disk by `matrices_i` projects to
( a transformed disk is an ellipse ). Differentiable with respect to `points` and `matrices`, through
`ContinuousOtPlan1d` ( the exact method, on the host ). `ProjectedSumOfTents` is faster when all the tents are round.

| Attribute | |
|---|---|
| `domain` | The support as half-spaces `( directions, offsets )`, or `None`. `periodicity = target.domain` pairs its opposite facets. |
| `mass` | The total mass of the distribution ( 1 once normalized: the solvers normalize the distributions they are given ). |

### `.add_to_viz(viz, **kwargs)`

What this distribution shows of itself in a `Visualizer` -- NOTHING by default; a
subclass draws what is meaningful for it ( the centres of the gaussians, ... ) and grows
with the needs. Called by `SdotPlanNd.add_to_viz` for the target density.

### `.bounding_half_spaces()`

The support of the distribution as half-spaces `( directions, offsets )`, or `None` when it is not bounded.

## `Box`

```python
Box(origin=None, frame=None, density=1.0, nb_dims=None, target_mass=1.0)
```

A uniform density on a box: `origin + frame^T [ 0, 1 ]^d`. The rows of `frame` are the edges of the box, or `frame`
is their lengths ( an axis-aligned box ). By default the unit cube, in the dimension of the source it is used with.

## `ConvexHull`

```python
ConvexHull(points, density=1.0, **kwargs)
```

The `Polytope` of the convex hull of `points` ( `[ n, d ]`, in any order, in any dimension ). Points inside the hull are
ignored. Raises if the hull is flat ( all the points in a hyperplane ).

## `Polytope`

```python
Polytope(directions, offsets, density=1.0, target_mass=1.0, volume=None, **kwargs)
```

A uniform density on the convex polytope `directions . x <= offsets` ( `[ nb_cuts, d ]`, `[ nb_cuts ]` ), zero
elsewhere. `ConvexHull( points )` builds one from points.

| Attribute | |
|---|---|
| `domain` | The support as half-spaces `( directions, offsets )`, or `None`. `periodicity = target.domain` pairs its opposite facets. |
| `mass` | The total mass of the distribution ( 1 once normalized: the solvers normalize the distributions they are given ). |
| `volume` | the volume of the polytope ( a host float ) |

### `.add_to_viz(viz, **kwargs)`

What this distribution shows of itself in a `Visualizer` -- NOTHING by default; a
subclass draws what is meaningful for it ( the centres of the gaussians, ... ) and grows
with the needs. Called by `SdotPlanNd.add_to_viz` for the target density.

### `.bounding_half_spaces()`

the polytope itself

## `Image`

```python
Image(values=None, frame=None, pixel_frame=None, target_mass=1.0, degree=0, interpolation=None, **kwargs)
```

Piecewise function on a grid: a constant per pixel ( `degree = 0` ), or a polynomial of degree `degree` along each axis.

`degree = P > 0`: `values` is `[ pixels..., ( P + 1 )^d ]`, the BERNSTEIN coefficients of each pixel, in its own coordinates
`t` in `[ 0, 1 ]^d`, flattened in C order ( the first axis the slowest ): `rho = sum_alpha c_alpha prod_a B_{ alpha_a, P }( t_a )`.
Coefficients `>= 0` give a density `>= 0`, and the mass of a pixel is its volume times the mean of its coefficients.
They are stored in the field `coeffs` ( `values` stays unset ).

Each square/cube/hypercube is defined by `origin` and `frame( dir ) * knots( ... )`: the FIELD `frame` is the
frame of ONE pixel ( its rows: the edges of a pixel ).

By default, knots is equal to 0, 1, ... for each dim.

What the constructor takes is said for the WHOLE image: `Image( values )` fits the image in the unit square
( cube... ) at `origin`, its longest side of length 1, the proportions kept. `frame` gives the edges of the whole
image ( rows, or their lengths for an axis-aligned image ), `pixel_frame` those of one pixel ( the field ).
With `knots`, the pixels are where the knots say: the default frame is the identity.

| Attribute | |
|---|---|
| `constant_on_pieces` | ( partial transport: `PowerDiagram( sink_weight = ... )` ) |
| `degree` | the degree along each axis ( 0: a constant per pixel ) |
| `domain` | The support as half-spaces `( directions, offsets )`, or `None`. `periodicity = target.domain` pairs its opposite facets. |
| `mass` | The total mass of the distribution ( 1 once normalized: the solvers normalize the distributions they are given ). |

### `.add_to_viz(viz, **kwargs)`

What this distribution shows of itself in a `Visualizer` -- NOTHING by default; a
subclass draws what is meaningful for it ( the centres of the gaussians, ... ) and grows
with the needs. Called by `SdotPlanNd.add_to_viz` for the target density.

### `.bounding_half_spaces()`

The support of the distribution as half-spaces `( directions, offsets )`, or `None` when it is not bounded.

## `SplineGrid`

```python
SplineGrid(values, degree=3, frame=None, pixel_frame=None, origin=None, interpolate=False, target_mass=1.0)
```

A smooth density on a grid of pixels: the tensor-product B-spline of degree `degree` ( `C^{ degree - 1 }` ) whose control
coefficients are `values`, one per pixel, at its center. Non-negative `values` give a non-negative density. The grid is placed
like that of an `Image` ( `frame`, `pixel_frame`, `origin` ), and the density is zero outside it.

`interpolate = True`: `values` are SAMPLES at the centers of the pixels instead, and the coefficients are those of the spline that
goes through them. Such a spline can dip below zero near a sharp edge: it is then refused ( a `ValueError` ), and a lower degree,
or `interpolate = False`, keeps it non-negative.

It is an `Image( degree = degree )`: each span of the spline is a polynomial, written in the Bernstein basis of its pixel.
Differentiable with respect to `values`.

## `SumOfGaussians`

```python
SumOfGaussians(positions, sigmas, weights=None, target_mass=1.0, support_sigmas=6.0, support_box=None, **kwargs)
```

A mixture of isotropic gaussians: `positions` `[ k, d ]` their centers, `sigmas` `[ k ]` their standard deviations,
`weights` `[ k ]` their masses ( not their heights; equal by default ). Differentiable with respect to all three.

Its support, which bounds the domain of a transport, is the box holding every gaussian up to `support_sigmas`
standard deviations ( 6 by default ), or the box `support_box = ( lo, hi )`.

| Attribute | |
|---|---|
| `domain` | The support as half-spaces `( directions, offsets )`, or `None`. `periodicity = target.domain` pairs its opposite facets. |
| `mass` | The total mass of the distribution ( 1 once normalized: the solvers normalize the distributions they are given ). |

### `.add_to_viz(viz, color='#d62728', **kwargs)`

The centres of the gaussians, as points.

### `.bounding_half_spaces()`

the box `[ c_i - k s_i, c_i + k s_i ]` united over the gaussians ( see the class docstring ) -- `None` without
`support_sigmas`. The DOMAIN is a constant of the transport ( nothing differentiates through it ): it is computed on
DETACHED parameters. Readable on the host, it is a numpy box; under a trace ( `jax.jit`, `jax.grad` ), its offsets are
traced arrays of the framework -- a `PowerDiagram` cuts its domain with them where they are ( `_domain_cell` ).

### `.periodic_support()`

the fundamental domain of a periodicity: `support_box`, which a periodic mixture must declare -- the box of its
tails ( `support_sigmas` ) depends on the gaussians, and would make a period of them

## `Mesh`

```python
Mesh(nodes, simplices, values=None, target_mass=1.0, degree=1, **kwargs)
```

A piecewise linear density on a mesh of simplices ( triangles in 2D, tetrahedra in 3D ), zero outside.

`nodes` `[ nb_nodes, d ]`, `simplices` `[ nb_simplices, d + 1 ]` ( indices of nodes ). `values`: `[ nb_nodes ]` for a
continuous density ( one value per node ), or `[ nb_simplices, d + 1 ]` for a density discontinuous between simplices
( one value per corner of each simplex: zeros make a hole ). Constant by default. Differentiable with respect to
`values`. `degree = 0`: a density CONSTANT on each simplex, the mean of its corner values ( what partial transport takes in
3D: `PowerDiagram( sink_weight = ... )` ).

| Attribute | |
|---|---|
| `constant_on_pieces` | ( partial transport in 3D: `integration/InBall3.h` ) |
| `domain` | The support as half-spaces `( directions, offsets )`, or `None`. `periodicity = target.domain` pairs its opposite facets. |
| `mass` | The total mass of the distribution ( 1 once normalized: the solvers normalize the distributions they are given ). |

### `.add_to_viz(viz, **kwargs)`

What this distribution shows of itself in a `Visualizer` -- NOTHING by default; a
subclass draws what is meaningful for it ( the centres of the gaussians, ... ) and grows
with the needs. Called by `SdotPlanNd.add_to_viz` for the target density.

### `.bounding_half_spaces()`

the box of the mesh, widened by a margin ( `MARGIN` times its largest side ): the cells must be free to move
past the border of the mesh, otherwise the border would look fixed to the derivatives while it is not

### `.from_contours(contours, box=None, mesh_size=0.05, inside=1.0, outside=0.0, margin=0.2)`

a 2D mesh generated by `pygmsh` ( needs it installed ) from closed CONTOURS: `contours` is a list of `[ n, 2 ]` arrays of
points ( in order, not repeated at the end ), each one the border of a region. The regions are paved with triangles, together
with a box around them, whose edges follow the contours ( no triangle straddles one ). The density is `inside` ( 1 ) on the
triangles within a contour and `outside` ( 0 ) on those of the box around.

`box` is `( lo, hi )`, or `None` for the box of the contours widened by `margin` times its largest side. `mesh_size` is the
target length of the edges ( a number, handed to `pygmsh` for the points of the contours and the box ).

### `.periodic_support()`

the box of the mesh, WITHOUT the margin of `bounding_half_spaces`: what a periodicity repeats ( `periodicity = True` reads
its periods from it )

### `.random_points(n, seed=None)`

`n` points drawn by the density ( a host `[ n, d ]` array ): the simplices by their mass, then in each one by rejection on
its affine density -- the start of `sdot.quantization`. Drawn in the box of the domain, the seeds that fall where the
density is zero ( around the mesh, in a hole ) have no mass, and the first solve crawls

### `.with_values(values, current_mass=None)`

the same mesh ( geometry, hierarchy ) with other DG1 values `[ nb_elems, d + 1 ]`, in the order of `self.simplices`

## `CodimMesh`

```python
CodimMesh(nodes, simplices, values=None, width=None, target_mass=1.0, alpha=15.0, margin=0.25, quadrature=False, smoothed=False, continuation='blend', **kwargs)
```

A measure carried by a mesh M of LOWER dimension: segments in 2D or 3D, triangles in 3D ( `Mesh( nodes, simplices )` with
fewer than `d + 1` nodes per simplex gives one ). `values` is `rho` at the nodes of M ( P1, ones by default ): the measure is
`rho` times the length ( area ) on M, and its cells are integrated exactly ( `CodimMeasureDensity` ).

THE CONTINUATION of the solver ( when a start leaves cells without mass on M ) goes through smoothed densities,
`rho exp( -d^2 / s^2 ) / ( sqrt( pi ) s )^k` ( `k` the codimension: every stage has the mass of the measure ), `d` the distance
to M and `rho` its value at the closest point of M, integrated in closed form on the ENVELOPE of M ( `sdot.envelope`: the
generalized Voronoi diagram of its elements, simplices where `d` and `rho` are affine, in the box of M widened by `margin`
times its diagonal ), from wide down to `width`, and then the measure itself ( `sdotplan/convolved/CodimMesh.h` ).
`continuation = "blend"` ( the default ) adds to each stage a constant background on the box of the envelope, `2 T0 s / diag`
of the mass: the smoothed stages are optimal in LAYERS of cells along M down to widths of the order of `nu^2 / d` ( `nu` the
length of M per seed, `d` their distance to M ), and the background keeps the cells of the outer layers alive while the
widths go down there; `"smoothed"` has none. Default `width`: `DEFAULT_WIDTH` times the diagonal of M ( `1e-12` with the
blend: the descent stops as soon as the measure takes the weights, `1e-5` without ). `smoothed = True` gives the smoothed
density at `width` instead of the measure ( a check, or a density of its own ).

`alpha`: the widest angle of the fans of the envelope, in degrees ( `d` is over-estimated by at most `1 / cos( alpha / 2 )`
around the nodes, and the edges in 3D ). `quadrature = True` integrates the smoothed pieces by `PointwiseDensity` ( a check ).

| Attribute | |
|---|---|
| `domain` | The support as half-spaces `( directions, offsets )`, or `None`. `periodicity = target.domain` pairs its opposite facets. |
| `mass` | The total mass of the distribution ( 1 once normalized: the solvers normalize the distributions they are given ). |

### `.add_to_viz(viz, **kwargs)`

What this distribution shows of itself in a `Visualizer` -- NOTHING by default; a
subclass draws what is meaningful for it ( the centres of the gaussians, ... ) and grows
with the needs. Called by `SdotPlanNd.add_to_viz` for the target density.

### `.bounding_half_spaces()`

the box of the envelope: the density is positive in all of it

### `.element_integrals()`

`int rho exp( -d^2 / width^2 )` over each simplex of the envelope ( host arrays, closed forms ): the smoothed density

### `.inscribed_box()`

the box of M, widened by the width ( flat for a straight line ): the density is positive everywhere, and largest there

### `.m_integrals()`

`int rho` over each simplex of M ( host arrays )

### `.normalized_version(nb_dims=None)`

`rho` and the envelope scaled together, for the measure ( or the smoothed density ) to have the target mass

### `.random_points(n, seed=None)`

`n` points drawn on M ( a host `[ n, d ]` array ): the simplices by their mass, then uniformly in each one -- the start
of `sdot.quantization`, admissible for the measure on M itself ( drawn in the box, most seeds miss M and the first solve
goes through the whole continuation )

### `.with_width(width, quadrature=None, smoothed=None)`

the same envelope at another width ( and `quadrature`, `smoothed` )

:::
