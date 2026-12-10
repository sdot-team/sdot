# Roadmap

What we are working on. Nothing on this page is available yet: names and interfaces may still change.

## Ground metrics

- **Periodic metrics**, beyond [Ground Metrics](./ground-metrics/periodicity): the CUDA solve with rotations and symmetries ( or an
  image whose box the group does not translate along its axes ), 1D ( the circle ), the `"limits"` Newton step, the width
  continuation of an image.
- **Partial transport**, beyond [Ground Metrics](./ground-metrics/partial): a source heavier than the target, the
  penalized variant ( a sink of fixed weight ), gaussian targets and polynomial images, densities affine on pieces in 3D
  ( `Mesh( degree = 1 )` ), the card in 3D and with an image, the card's own linear solver for the bordered system.
- **Radial kernels**: costs built from radial functions of $\|x - y\|$, e.g. polynomials, piecewise functions... Beyond
  `RadialExp` ( [Fokker-Planck](../examples/fokker-planck) ): the card in 3D, other densities than constant pieces, with a periodicity
  or a sink.

## Derivatives

- **Aggregates with a periodicity**: [duplicates and close seeds](./duplicates) in a periodic domain.
- **The frame of a target** through a periodicity or in partial transport, and the nodes of a mesh.

## Solver

- **Clouds spread evenly over many decades of scale**, with no gap between the scales ( so the aggregates of
  [duplicates and close seeds](./duplicates) do not take them ): 1e6 seeds at radii $0.4 \cdot 10^{-6u}$ ( $u$ uniform ) for a
  uniform target stagnate in 2D, while 1e5 converge. The cause is the start: from the Voronoi diagram, 65 % of the cells
  begin 3 to 19 decades under their mass, and the damped Newton cannot leave it ( even the exact Newton direction empties
  286 000 cells at a step of 1e-8 ). Neither the precision of the weights nor the linear solver is the limit. What is
  missing: a start that keeps every cell non-empty, e.g. coarse to fine over nested subsamples ( giving each new seed the
  weight of its coarse neighbour, or the coarse lower envelope at its position, still empties cells ). Measured
  2026-12-08.

## Distributions

- **`PolynomialCells`**: piecewise polynomial densities on a polyhedral cell decomposition, the most general target.

## Tomography

- **Anisotropic tents on the card**, with `with_gradient`, and in 3D from 2D projections ( [Projected Sources](./distributions/projected) ).

## Parallel runs

Beyond [Running in Parallel](./parallel):

- **Derivatives with spread positions**: the measures are differentiable when the positions are given whole ( `nb_boxes` ), not yet
  when they are split between ranks.
- **The boxes made by the ranks**: the seeds redistributed by exchanges instead of on the host, more than 52 boxes, boxes of
  different sizes on JAX devices.
- **More than the measures**: moments, the transport itself ( a distributed Newton ), 3D, densities split like the boxes.
- **Out of core** on several ranks ( `max_resident` works on one ), boxes kept on disk, dask or zarr arrays as inputs.
- **Speed**: `loom.route` and `loom.scatter_add` in parallel, irregular exchanges on GPUs, runs on several GPUs and nodes.

## Norms

- $W_1$, ...

## Examples in progress

- **Crowd motion**: congested crowds as a Wasserstein gradient flow.
- **Incompressible Euler**: geodesics in the space of measure-preserving maps ( Gallouët-Mérigot scheme ).
