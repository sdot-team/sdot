# Against discrete-discrete solvers

POT and GeomLoss ( with KeOps ) solve optimal transport between two sets of weighted points. sdot solves it between
points and a **density**. They do not compute the same thing, and one is not an intermediate step of the other:

* semi-discrete transport from `n` diracs to the uniform measure of a domain is a problem of its own. Its solution is a
  power diagram: each dirac gets a whole cell of the domain;
* discrete-discrete transport to `m` points sampling that domain is another problem. Its solution depends on where the
  points are, and only tends to the semi-discrete one as `m` grows.

So the comparison below answers one question only: **if what you want is the transport to a density**, what does it cost
to go through a discretization of that density, and how close do you get? If your target is a set of points, sdot is not
the tool ( see [the last section](#limits) ).

## The test

`n` uniform random diracs in the unit square, sent to the uniform measure on a pentagon ( the square with a corner cut
by `x + y <= 1.6` ). sdot takes the pentagon as it is. GeomLoss and POT take `m` points ( `m = n` or `m = 4 n` ) placed
by Lloyd iterations, i.e. a close to optimal quantization of the pentagon, computed once beforehand and not counted in
the times. Both solve the entropic problem, with a `blur` ( epsilon = 2 `blur`^2 ) to choose. The script is
`bench/bench_discrete.py`. Everything is computed in double precision, on a node of Jean Zay: an H100, or 24 cores of
its Xeon 8468 without the card.

The reference is sdot itself run to a relative mass error of 1e-6. The error on the **map** is the rms distance between
the image of each dirac ( barycentric projection of the plan ) and the barycenter of its semi-discrete cell, in units of
`h = n^(-1/2)`, the spacing of the diracs: 1 means "off by one neighbour". The timed sdot solves stop at a relative mass
error of 1e-3.

GeomLoss has two main settings, the `blur` and the `scaling` of the epsilon annealing. We swept both ( `blur` in 0.01,
0.003, 0.001; `scaling` in 0.5, 0.9, 0.99; on the CPU, without `blur = 0.01` and `scaling = 0.99`, and at 1e6 with
`blur = 0.003` only ). `m = 4 n` is tried up to 1e5. For each `n`, the
curves take the fastest setting whose map error is below a given level: 1 spacing, or 0.3 spacing. A missing point
means that no setting reached the level within the time limit.

## Time against the number of diracs

<BenchChart chart="discrete_n" />

On the H100, for a map good to one spacing, GeomLoss is faster than sdot up to about 1e4 diracs, and 6 times slower at
1e6 ( 4 s against 0.67 s ). For a map good to 0.3 spacing it takes 126 s at 1e6. On the CPU sdot is faster at every
size. POT's `sinkhorn_log` stores the `n x m` costs: it stops at 1e4 diracs.

sdot alone goes further: on the H100, 1e7 diracs take 32 s ( 9.7 GB on the card ) and 5e7 take 258 s ( 46 GB ); 1e8 does not
fit in the 80 GB of the card ( the solve asks for about 100 GB: a little under 1 KB per dirac ). On 24 CPU cores, 1e7
takes 166 s ( 20 GB ). Time per dirac grows a little with `n`, because the Newton method needs more iterations ( 22, 33, 49 at
3e6, 1e7, 5e7 ). The first solve of a size is slower than the next ( 102 s then 32 s at 1e7 on the card ): the figures are the
best of two. GeomLoss ( same card, double precision, targets on a lattice ) needs 33 s at 3e6 for a map good to 1 spacing ( sdot: 4.9 s ), and 360 s at 1e7 for a map within 1.4 spacing ( sdot: 32 s ); nothing sharper finished at 1e7 within 25 minutes. Its time grows roughly as `n²` ( KeOps is exact, the multiscale scheme only coarsens it ), so 5e7 would take hours: it was not run, and the sdot reference itself did not reach its tolerance there in 200 iterations.

The error on `W2^2` follows another order than the error on the map: the entropic bias and the discretization error have
opposite signs and can cancel. So a good cost does not imply a good map.

## Memory

Peak memory of the process on the card, as `nvidia-smi` sees it ( measured on an RTX 2080 Ti, `m = n` or `4 n`, GeomLoss in
single precision ):

| n | sdot | GeomLoss, fastest | GeomLoss, most accurate map |
|---|---|---|---|
| 1e4 | 0.26 GB | 0.46 GB | 0.42 GB |
| 1e5 | 0.39 GB | 1.2 GB | 0.36 GB |
| 1e6 | 1.2 GB | 0.42 GB ( `scaling = 0.9` ) | 0.42 GB |

GeomLoss, with KeOps and its multiscale backend, is about 3 times lighter at 1e6: it stores a few vectors per point. sdot
does not keep the geometry of the diagram. In 2D its working memory is about 900 bytes per dirac ( 0.84 GiB measured at
1e6 ): the list of each cell's neighbours ( for two diagrams, the accepted one and the trial one ), the Newton system and
its multigrid. A plan holds this
memory as long as it lives.

## Two sets of points: sdot as a first guess

Now the target is a set of `n` points, and the exact assignment is wanted ( `bench/bench_discrete_continuation.py`, a
prototype, not a function of the library ). In 2D:

1. semi-discrete transport from the sources to an image of the targets ( their histogram, smoothed by one pixel ), on
   finer and finer grids;
2. each target keeps as candidates the `k` sources of smallest power distance with the weights found;
3. POT's exact network simplex on this sparse graph, then the pairs with a negative reduced cost are added and the
   problem solved again, until there is none: the result is the exact optimum, whatever the first guess was.

The semi-discrete solve alone does not reach the discrete solution: an image is not a set of points. It only chooses the
pairs to look at.

The point of comparison is an entropic solver with a usable epsilon, on the same clouds: GeomLoss on the card, with its
multiscale backend, `scaling = 0.9`. It does not return the exact assignment; its errors are measured against the
certified one ( map error in spacings, as above ). RTX 2080 Ti, 16 CPU threads ( the simplex uses one ):

| targets | n | exact, sdot's weights | exact, nearest neighbours | GeomLoss `blur = 0.01`: time, map, cost | GeomLoss `blur = 0.001`: time, map, cost |
|---|---|---|---|---|---|
| uniform | 1e3 | 0.58 s | 0.06 s | 0.08 s, 0.59, 6 % | 0.11 s, 0.65, 3.3 % |
| uniform | 1e4 | 1.5 s | 4.5 s | 0.10 s, 0.67, 20 % | 0.15 s, 0.64, 3.8 % |
| uniform | 1e5 | 150 s | not run | 0.14 s, 0.86, 34 % | 0.22 s, 0.62, 6 % |
| two clusters and a ring | 1e3 | 0.29 s | 1.1 s | 0.07 s, 1.8, 2 % | 0.10 s, 1.8, 2 % |
| two clusters and a ring | 1e4 | 11 s | not converged after 50 rounds ( 250 s ) | 0.09 s, 5.6, 2 % | 0.13 s, 5.6, 2 % |

If a map off by one spacing ( or a few, for targets far from the sources ) is acceptable, the entropic solver is the
right tool: it is 10 to 1000 times faster. What sdot's weights bring is for the **exact** assignment: the semi-discrete
step takes less than 1 s here, the network simplex on the sparse graph does the rest, and nearest neighbours as
candidates stop working when the targets are far from the sources.

### Directly, with gaussians

The other way is to give the density `SumOfGaussians( y, sigma )` of the `n` targets, with the same mass on each, and to
let `sigma` go down: when it is much smaller than the gaps, each cell holds one gaussian and the barycenter of cell `i` is
the target of dirac `i`. The solver already has what this needs: a tree of the gaussians ( `GaussianTree.h`: a cell only
sees the terms that weigh on it, and far groups are merged at the width of the stage ) and the continuation in width.
H100, double, `sigma = c h` ( `h = n^(-1/2)` ), `bench/bench_discrete_gaussians.py`; "right target" is the share of the
diracs whose barycenter is nearest to their target in the exact assignment:

| targets | n | c = 1 | c = 1/4 | c = 1/16 | c = 1/64 |
|---|---|---|---|---|---|
| uniform | 1e3 | 0.57 s, 50 % | 1.3 s, 68 % | 2.8 s, 83 % | 7 s, fails |
| uniform | 1e4 | 4.1 s, 48 % | 12 s, 69 % | 51 s, 83 % | 71 s, fails |
| two clusters and a ring | 1e3 | 5.5 s, 29 % | 7.3 s, 58 % | 8.2 s, 72 % | 18 s, fails |
| two clusters and a ring | 1e4 | 102 s, 32 % | 118 s, 56 % | 152 s, 66 % | - |

( one solve from nothing for each width; GeomLoss answers these problems in 0.1 s, and the exact solve above takes 0.6 s at
1e3 and 1.5 s at 1e4. )

* **It does not reach the exact assignment.** The share of right targets rises slowly as `sigma` falls and the solve stops
  converging before it reaches 100 %: with random points the reduced costs of the best and second best targets of a dirac
  come very close, and `sigma` has to go under that gap. Its smallest value shrinks with `n`.
* **A diagram of gaussians costs about 3000 times a diagram of a constant density** ( 24 us per cell on the H100 at 1e4,
  against 0.009 us at 1e7 ): the exact integral of each term over each cell, with `erf`s. The tree is there; what is left is the cost of one term.
* **A better start does not help where it matters.** Going down by `sqrt( 2 )` each stage, with each stage started from the
  previous weights, from their extrapolation in `s`, `s^2` or `log s`, or from the tangent `dw/ds` ( a difference of two
  solves of the same problem: the implicit derivative, to 1e-3 ), the Newton iterations per stage are 3 to 5 for `c >= 1/4`
  with the tangent ( 4 to 8 without ), then climb whatever the start: 9, 11, 39 for the tangent at `c` = 1/16, 1/23, 1/32 ( 9, 18, 23
  warm ), and no start converges below `c` of about 1/45 ( 1e3 points, `bench_discrete_gaussians_tangent.py` ). The tangent
  costs a solve per stage and brings nothing in the end. What limits it is the conditioning of the Newton system at a small
  width, not the start.

So the semi-discrete solver can do discrete-discrete this way, but a first guess for an exact solver ( above ) or an
entropic solver does the job faster, and with this solver the ground truth is not reached.

## Limits

The test above is the one sdot is made for: a density, in 2D.

* **The target must be a density.** For two sets of points, sdot can only help an exact solver, as above; it does not
  solve the discrete problem, and an entropic solver is much faster if an approximate answer is enough.
* **Dimension.** A power diagram gets expensive very quickly with the dimension. The card solvers only exist in 2D and
  3D; from 4D on sdot runs on the CPU. Sinkhorn solvers only see pairwise distances and keep working.

<BenchChart chart="discrete_dim" />

  sdot did not finish in 10 minutes for 1e5 diracs in 5D, nor for 1e4 in 6D.
  In 5D and 6D the targets of GeomLoss are random points ( the Lloyd quantization is itself an sdot computation ) and no
  accuracy is reported: there is no reference. The accuracy of an entropic solver with that few points in high dimension
  is its own subject.
