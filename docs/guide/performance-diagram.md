# Performance: Power Diagrams

The cost of the diagram alone, for fixed weights ( the inner loop of every solver ), and of its exact dual.

## One power diagram

The cost of computing every cell's measure for fixed weights, the inner loop of every solver, per dirac. On the CPU, the
same clouds go through CGAL ( `Regular_triangulation_2/3`, bulk insertion ), which then rebuilds and clips every cell so
that both sides give the same result, and through geogram ( Lévy's `exploragram`: Delaunay triangulation of the lifted
seeds, then the cells restricted to a mesh of the box ), whose cell measures match sdot's to 1e-10.

sdot is timed twice. From scratch, like the others: the tree, the diagram and its first measures. Then PREPARED: a Newton
solve, a Lloyd step or a gradient flow at fixed positions computes many diagrams on the same diracs, and each new one
reuses the tree and the neighbours found by the previous one. CGAL and geogram have nothing to reuse: each new weight
vector costs their whole chain again. On the cards ( kernel time, double ), a diagram is a prepared one.

<BenchChart chart="diagram" />

On the 128 cores and a uniform cloud of 1e6 diracs, a 2D diagram costs 112 ns per dirac from scratch and 26 ns prepared;
a 3D one 248 ns and 106 ns. From scratch, the tree is about two thirds of the 2D time on 128 cores: it gains only 5× over
one thread. An H100 brings a prepared diagram down to 7 ns in 2D and 97 ns in 3D, and one from scratch to 8 ns and
99 ns: the card builds its tree in one call, for almost nothing. A 2080 Ti takes 57 ns and 600 ns prepared, 61 ns and
610 ns from scratch: its double units are few ( 12 ns and 270 ns in float ).
In float, the cell measures match the double kernel to a median relative error of about 1e-14 in 2D: the `mixed` mode
then finishes the solve in double.

### Scaling with the threads

A diagram is cut cell by cell, with no shared state. In 3D a prepared diagram gains 83× on 128 cores ( 100× in cycles ),
the clustered 3D clouds 34× and 53×. In 2D the cells are cheap and the memory bandwidth limits the gain to 43× on 128 cores
( 84× in cycles: the clock drops to 1.5 GHz ), and it stops gaining past 96 threads. On the clustered 2D clouds the cells are
uneven and the gain is lower ( 12× to 24× ). CGAL's 2D triangulation is sequential. Its
3D one runs in parallel ( TBB ) and gains 10× up to 32 threads, then slows down: 6× at 64 threads, and once the threads
span both sockets it collapses: at 128 threads it is 1.6 times as slow as on one thread. On the clustered 3D clouds it stops
gaining past 16 threads ( 5× ) and then does the same, 7 times as slow as on one thread at 128. geogram builds the cells in
parallel, but its triangulation is sequential in 2D and gains about 2× in 3D, and it is most of the cost: in all, geogram
gains at most 3.5× in 3D ( at 64 threads ) and 2× in 2D.

### Scaling with the number of diracs

The CPU on all its cores, and each card, from 1e3 to 1e7 uniform diracs, in time per dirac: a flat curve is a cost linear
in `n`.

<BenchChart chart="n_diagram" />

On a card, a diagram of less than about 1e5 diracs does not fill the SMs, and below 1e4 the launches set its cost. Up
there, an H100 computes a prepared 2D diagram in 5 ns per dirac at 1e7 ( float ), and a 3D one in 79 ns; a 2080 Ti in
15 ns and 310 ns. From scratch, the tree adds 1 to 8 ns per dirac.

## Diracs on a regular grid

The centres of an `N x N` grid of the unit square, three sets of weights: zero ( a Voronoi diagram, every cell a square ),
those of a transport to a smooth density ( `sines` ), and those of a transport of a ring of mass over a floor of 1e-3 to a
gaussian ( `sharp`: long, thin cells across the ring ). The weights come from a solve to 1e-9; the diagram is then
computed once, at fixed weights.

The grid's own geometry ( `dedicated` ) builds every cell from its 3 x 3 neighbours, integrates it and adds it to a table of
zones of the grid in one pass: on a zone, the cells built from fewer seeds contain the true ones, so the sum of their areas in
the zone exceeds the zone's area unless all of them are exact. The cells that touch a zone that fails are built again with
the seeds within twice their radius, and fill a table of the halves of the bad zones, until none fails: the result is exact
whatever the weights. A cell that a seed of ring 2 cuts ( a test on its support, `2 h( k ) > |k|^2 + psi_i - psi_j` ) goes
to ring 2 at once. What a cell keeps between the passes is a level and a box, nothing of its geometry. `former` is the
previous dedicated path: local certificates on each cell, then an exact clipping out to a radius of security set by the
largest weight. sdot, CGAL and geogram get the same seeds as a cloud.

<BenchChart chart="grid_diagram" />

On one thread, at 1024 x 1024, the dedicated geometry costs 27 ns per dirac with the Voronoi weights, 65 ns with the sines
and 118 ns with the sharp ones, the areas and the weights of the hessian included: 23 to 36 times less than sdot on the cloud
( 780, 1 500 and 4 270 ns ), 9 to 54 times less than CGAL ( 1 080 to 1 460 ns ). The former dedicated path is slower even on
the easy weights ( 86 ns ), and on the sharp ones its radius of security follows the largest weight: 18 µs per dirac at
1024 x 1024, and it grows with `N`. geogram's measures are wrong on these grids: its triangulation of the lifted
seeds leaves cells empty where four seeds are cocircular, and the measures sum to between 0.12 and 0.86 of the box on most
runs; its times are shown, not its results.

On an H100 the dedicated geometry takes 0.28 to 0.5 ns per dirac on the easy weights and 1.4 ns on the sharp ones ( the
former path: 390 ns ), the wall time of the call; sdot's cloud path, kernel time, 4 to 10 ns. On the 2080 Ti the cloud path
takes 36 to 90 ns in double.

<BenchChart chart="grid_diagram_threads" />

The dedicated geometry gains 7× up to 32 threads with the Voronoi weights ( 3.8 ns per dirac ), 14× with the sines and 8×
with the sharp ones ( 14 ns ), then slows down past 64 threads ( 6.5 to 22 ns on 128 ). sdot's walk on the cloud,
prepared, gains 38 to 87× on the 128 cores and stays behind ( 20, 21 and 49 ns ). geogram gains at most 1.7×; CGAL's 2D
triangulation is sequential.

## Exact connectivity

sdot is not built for this: its cells are cut in floating point, and two cells may disagree about a vertex where several
seeds are almost on a sphere. `dual()` gives the regular triangulation restricted to the box, checked against qhull's on
random clouds. Where seeds are tied ( a grid, rings, seeds on a circle ) it gives one of the valid triangulations of the
tie.

In 2D, the connectivity is REPAIRED. Each cell is cut in floating point and only gives its list of neighbours. An edge is
kept when both of its seeds list it. When two kept edges cross ( the two diagonals of a square of a grid ), a single power
test removes one. The faces left are triangulated by one seed each. A triangle that its three cells propose is kept as it
is; a larger face is cut by the triangulation of its polygon that lies lowest on the lifted paraboloid. Each choice is made
once, so no two cells can disagree, and the floats only rank the choices. On random clouds almost every seed takes the
direct path, where its neighbours agree all around it. A tie of hidden seeds that leaves a face touching itself sends the
call to the certified path below.

In 3D each cell is cut in floating point, then CERTIFIED. A cell passes when no plane came within `1e-11` ( relative ) of
one of its vertices during the cut, and no vertex lies that close to a plane that is not its own. Its vertices are then
those of the exact cell. Only the doubtful cells are cut again with canonical predicates ( in double-double, with a
symbolic perturbation of the ties ). On random clouds, about one cell in ten thousand is cut again. On a grid, every cell
is. Double-double is not always enough: on a 2D grid of 10⁶ seeds nudged by 1e-14, a square is cocircular to 4e-35 and two
canonical cells take different diagonals ( the repair does not depend on such a precision ).

<BenchChart chart="dual" />

A triangulation is what CGAL and geogram are made for, and on one thread CGAL stays ahead, and geogram in 3D: the
certification costs about a cell's worth on top of the cell itself. On the 128 cores sdot takes 169 ns per seed in 2D and
480 ns in 3D. On a grid, where every cell is cut canonically, it is ten times slower.

### Scaling with the threads

3D gains 37× on 128 cores ( 46× in cycles ), the clustered 3D clouds 26× and 43×. A uniform 2D cloud gains 9× and stops
there from 32 threads on: a 2D cell is too little work for its memory traffic. The clustered 2D clouds gain 4× and 9×.
CGAL's 2D triangulation is sequential: its time on one thread is drawn flat ( dashed ) over the threads.

## The tables

### One power diagram

<BenchTable table="diagram" />

On the GPU, each card in its own columns:

<BenchTable table="gpu_diagram" />

A sequence of diagrams on the same diracs, at the weights of a real solve: each next diagram either from the graph of the
previous one ( the rings, proved cell by cell by the zones ) or by the walk in the tree. In one call, the rings make the next
2D diagram twice as fast as the walk on 1 thread ( 698 against 1610 ns ) and on 128 ( 28 against 53 ns ); a call each
( `PowerDiagram.weights = w`, then `measures` ) keeps the graph in the diagram, and pays per call a fixed cost that the
threads do not divide ( about 100 ms at 1e6 ).

<BenchTable table="sequence" />

### Diracs on a regular grid

<BenchTable table="grid_diagram" />

### Exact connectivity

<BenchTable table="dual" />


The machines and the protocol ( cold starts, repetitions, clocks ) are in the [appendix](./performance-setup#setup-and-protocol).
