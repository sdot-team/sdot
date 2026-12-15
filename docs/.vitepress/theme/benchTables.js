// The tables of the performance page, read from the files of `bench/page.py` ( `guide/bench/<machine>.json` ).
//
// A table has rows and columns; a cell is the run of a machine whose job and params match both the row's `m` and the
// column's `m` ( `kind`: where it computed, cpu or gpu ). A `gpu` column repeats for every card of `SOURCES.gpu`, headed by
// the card's name; a `cpu` one reads the machine of `SOURCES.cpu`. `group` heads the consecutive columns that share it.
// `v` reads the value from the run's results, `f` formats it ( the row's when the column has none ); `calc( get, row )`
// computes a cell from other runs instead ( `get( 'cpu', m )` reads the CPU machine, `get( 'gpu', m )` the card of the
// column: `src` says which machines the column repeats over ). `best`: the cell holding the smallest value of its row
// among the `best` columns of the same kind is shaded ( `true`: the value itself; a function: the number to compare ).
// ONE COLUMN PER PROGRAM AND KIND: the thread counts of a program ( `merge: 'threads'` ) share a column, `a / b / c`, headed
// `1 / 32 / 128 threads`, and so do the cards of a `gpu` column ( `2080 Ti / H100` ); the shading marks the value, not the cell.

// the machines ( the `name` of their file ) each tab of the page comes from ( `perfTab.js` ). x86: a node of 2 x 64 cores, the
// furthest the threads go. arm: a laptop. cuda: a consumer card and a cluster one, side by side ( a table, not a curve ).
export const SOURCES = { x86: [ 'n14' ], arm: [ 'mac' ], cuda: [ 'lmo', 'jz-h100' ] }

const ns   = x => x == null || x < 0 ? null : x >= 100 ? Math.round( x ).toLocaleString( 'en' ).replace( /,/g, ' ' ) : x.toPrecision( 2 )
const sec  = x => x == null ? null : x >= 100 ? `${ Math.round( x ) } s` : `${ x.toPrecision( 3 ) } s`
const mus  = x => x == null ? null : x >= 1000 ? `${ ( x / 1000 ).toPrecision( 2 ) } ms` : x >= 100 ? `${ Math.round( x ) } µs` : `${ x.toPrecision( 2 ) } µs`
const ratio = ( a, b ) => a == null || b == null ? null : `${ ( a / b ).toPrecision( 2 ) }×`
const thr  = r => r?.results?.threads

const CLOUDS = [
  { label: '2D uniform, Voronoi',      m: { case: 'uniform', dim: 2, wscale: 0 } },
  { label: '2D lines, Voronoi',        m: { case: 'lines_voronoi' } },
  { label: '2D lines, equal areas',    m: { case: 'lines_equal' } },
  { label: '3D uniform, Voronoi',      m: { case: 'uniform', dim: 3, wscale: 0 } },
  { label: '3D planes, Voronoi',       m: { case: 'planes_voronoi' } },
  { label: '3D planes, equal volumes', m: { case: 'planes_equal' } },
]
const nOf = r => r?.results?.n

// the columns of one program on the CPU: 1 thread, 8 threads and all the physical cores ( `page.py --threads`; a column with no
// run is left out, as the 8 threads of a machine of 8 cores, whose runs are those of all the cores )
const threadCols = ( group, m, v, f, best = true ) => [
  { group, label: '1', merge: 'threads', kind: 'cpu', m: { ...m, threads: 1 }, v, f, best },
  { group, label: '32', merge: 'threads', kind: 'cpu', m: { ...m, threads: 32 }, v, f, best },
  { group, label: r => `${ thr( r ) ?? 'all' }`, merge: 'threads', kind: 'cpu', m: { ...m, threads: 'cores' }, v, f, best },
]
const t1 = r => r.results.t_total_wall
const tGpu = r => r.results.t_jit_wall ?? r.results.t_total_wall
const nsSeed = r => r.results.ns_per_seed
const gridSolve = r => r?.status === 'PASS' ? r.results : null
const gridCell = x => x && ( x.converged ? `${ sec( x.t_total_wall ) } ( ${ x.iterations } )` : `no conv. ( ${ sec( x.t_total_wall ) } )` )
const gridBest = x => x?.converged ? x.t_total_wall : null
const nsKernel = r => r.results.ns_per_seed_kernel
const triSeed = r => r.results.t_triangulation / r.results.n * 1e9
const solve = x => x && ( x.converged ? sec( x.t_total_wall ) : `no conv. ( ${ sec( x.t_total_wall ) } )` )
const its = x => x && `${ x.iterations } / ${ x.diagrams }`


// THE 1D PAGE ( `bench_1d.py`, jobs `one_d*` of `page.py` ): batches of 256 problems
const wall = r => r?.results?.t_total_wall
const wall9 = r => r?.results && r.results.t_total_wall * 1e9                  // ( the charts take nanoseconds )
const exp0 = x => x?.toExponential( 0 ).replace( 'e+', 'e' )
const nRows = ns => ns.map( n => ( { label: exp0( n ), m: { n } } ) )
const DIRACS = { problem: 'diracs' }, IMAGES = { problem: 'images' }
// POT's time, down to an error of 1e-12: below, the rounding of both costs in double
const potTime = r => r?.results?.error >= 1e-12 ? wall9( r ) : null
const sdotCols = ( m, gm ) => [
  { group: 'sdot', label: 'all the cores', kind: 'cpu', m: { job: 'one_d', ...m, threads: 'cores' }, v: wall, f: sec },
  { group: 'sdot', kind: 'gpu', m: { job: 'gpu_one_d', ...( gm ?? m ) }, v: wall, f: sec },
]

// ONE DIAGRAM OF DIRACS ON A GRID ( jobs `grid_*` of `page.py` ): the centres of an N x N grid, three sets of weights
const GRID_CASES = [
  { label: 'Voronoi ( weights 0 )', m: { case: 'grid_voronoi' } },
  { label: 'mild ( transport to the sines )', m: { case: 'grid_sines' } },
  { label: 'sharp ( a ring of mass over 1e-3 )', m: { case: 'grid_sharp' } },
]
const GRID_N = 1048576
// the cloud path at the sines / sharp weights is a lone diagram at fixed weights, the ring guess absent: not the cost of a
// step, which the dedicated geometry gives ( Hugo, 2026-12-08 ). Voronoi only.
const voronoiOnly = v => r => r?.params?.case === 'grid_voronoi' ? v( r ) : null

export const TABLES = {
  grid_diagram: {
    note: 'ns per dirac, 1024 x 1024 diracs at fixed weights: the area of every cell, double ( the dedicated geometry also gives the weights of the hessian; on the card, wall time of the call ). dedicated: the grid\'s own geometry, zones = the zone certificate ( exact for any weights ), former = the local certificates and the exact clipping with the radius of security of max psi. sdot: the same seeds as a cloud ( the tree ), Voronoi only: at other weights a lone diagram is not the cost of a step. CGAL: its 2D regular triangulation ( sequential ), then the cells rebuilt and clipped. geogram: triangulation of the lifted seeds, then the cells restricted to a mesh of the box. Shaded: the fastest on the CPU, and on the GPU.',
    rows: GRID_CASES.map( r => ( { ...r, m: { ...r.m, n: GRID_N } } ) ),
    cols: [
      ...threadCols( 'dedicated, zones', { job: 'grid_dedicated', method: 'zones' }, nsSeed, ns ),
      { group: 'dedicated, zones', kind: 'gpu', m: { job: 'gpu_grid_dedicated', method: 'zones' }, v: nsSeed, f: ns, best: true },
      { group: 'dedicated, former', label: '1', kind: 'cpu', m: { job: 'grid_dedicated', method: 'cert', threads: 1 }, v: nsSeed, f: ns, best: true },
      { group: 'dedicated, former', kind: 'gpu', m: { job: 'gpu_grid_dedicated', method: 'cert' }, v: nsSeed, f: ns, best: true },
      ...threadCols( 'sdot, as a cloud', { job: 'grid_sdot' }, voronoiOnly( nsSeed ), ns ),
      { group: 'sdot, as a cloud', kind: 'gpu', m: { job: 'gpu_grid_diagram', kernel: 'double' }, v: voronoiOnly( nsKernel ), f: ns, best: true },
      { group: 'CGAL', label: '1', kind: 'cpu', m: { job: 'grid_cgal', output: 'measures', threads: 1 }, v: nsSeed, f: ns, best: true },
      ...threadCols( 'geogram', { job: 'grid_geogram' }, nsSeed, ns ),
    ],
  },
  diagram: {
    note: 'ns per dirac, the measure of every cell, double ( GPU: kernel time ). CGAL: triangulation ( in parallel in 3D only ), then each cell rebuilt and clipped ( over the threads ). geogram: triangulation of the lifted seeds, then the cells restricted to a mesh of the box. Shaded: the fastest on the CPU, and on the GPU.',
    rows: CLOUDS,
    cols: [
      { label: 'n', kind: 'cpu', m: { job: 'diagram', threads: 1 }, v: nOf, f: x => x?.toExponential( 0 ).replace( 'e+', 'e' ) },
      ...threadCols( 'sdot', { job: 'diagram' }, nsSeed, ns ),
      { group: 'sdot', kind: 'gpu', m: { job: 'gpu_diagram', kernel: 'double' }, v: nsKernel, f: ns, best: true },
      ...threadCols( 'CGAL', { job: 'cgal', output: 'measures' }, nsSeed, ns ),
      ...threadCols( 'geogram', { job: 'geogram' }, nsSeed, ns ),
    ],
  },
  dual: {
    note: 'ns per dirac, the exact dual: the regular triangulation, with exact predicates and a symbolic perturbation of the ties. sdot: `dual()`, the cells cut with canonical predicates, each simplex written by the cell of its smallest seed ( restricted to the box ); GPU: kernel time, double. CGAL and geogram: their regular triangulation of the whole space ( CGAL in parallel in 3D only; geogram\'s 2D one is sequential ). Shaded: the fastest on the CPU, and on the GPU.',
    rows: CLOUDS,
    cols: [
      ...threadCols( 'sdot', { job: 'dual' }, nsSeed, ns ),
      { group: 'sdot', kind: 'gpu', m: { job: 'gpu_dual' }, v: nsKernel, f: ns, best: true },
      ...threadCols( 'CGAL', { job: 'cgal_dual' }, nsSeed, ns ),
      ...threadCols( 'geogram', { job: 'geogram' }, triSeed, ns ),
    ],
  },
  sequence: {
    note: 'ns per dirac and per diagram, the weights of a real solve ( the iterates of Newton from 0 to the transport onto the uniform density: the weights move at every step ), the preparation ( tree ) apart, the first diagram ( walk ) left out. rings, one call: the diagrams one after the other in the same call, each from the graph of the previous one ( what the solver does ). rings, a call each: `PowerDiagram.weights = w` then `measures`, the graph kept in the diagram between two calls. walk: every cell by the tree, no graph. Shaded: the fastest.',
    rows: [
      { label: '2D uniform, 1e6', m: { case: 'uniform', dim: 2 } },
      { label: '3D uniform, 1e6', m: { case: 'uniform', dim: 3 } },
      { label: '2D lines ( equal masses ), 1e5', m: { case: 'lines_voronoi' } },
      { label: '3D planes ( equal masses ), 1e5', m: { case: 'planes_voronoi' } },
    ],
    cols: [
      ...threadCols( 'rings, one call', { job: 'sequence', method: 'rings' }, r => r.results.ns_per_seed_next, ns ),
      ...threadCols( 'rings, a call each', { job: 'sequence', method: 'calls' }, r => r.results.ns_per_seed_next, ns ),
      ...threadCols( 'walk', { job: 'sequence', method: 'walk' }, r => r.results.ns_per_seed_next, ns ),
    ],
  },
  newton: {
    note: 'A whole solve, cold start, tree included, `max |mass - target| / target <= 1e-6`. CPU: all the physical cores, double. GPU: jitted, `mixed`; speed-up: against the CPU.',
    rows: [
      { label: '2D uniform, 1e5',            m: { case: 'uniform', dim: 2, n: 100000 }, cpu: { n: 0 } },
      { label: '2D uniform, 1e6',            m: { case: 'uniform', dim: 2, n: 1000000 }, cpu: null },
      { label: '2D clustered ( 5 lines ), 1e5', m: { case: 'lines_voronoi' } },
      { label: '2D 512² image, 2e4',         m: { case: 'image' } },
      { label: '2D 4 gaussians ( σ = 0.02 ), 1e5', m: { case: 'gauss4' } },
      { label: '3D uniform, 1e5',            m: { case: 'uniform', dim: 3, n: 100000 }, cpu: { n: 0 } },
      { label: '3D uniform, 1e6',            m: { case: 'uniform', dim: 3, n: 1000000 }, cpu: null },
      { label: '3D clustered ( 4 planes ), 1e5', m: { case: 'planes_voronoi' } },
    ],
    cols: [
      { group: 'CPU', label: r => `${ thr( r ) ?? 'all' } threads`, kind: 'cpu', m: { job: 'newton', threads: 'cores' }, v: t1, f: sec },
      { group: 'CPU', label: 'iterations / diagrams', kind: 'cpu', m: { job: 'newton', threads: 'cores' }, v: r => r.results, f: its },
      { group: 'GPU', kind: 'gpu', m: { job: 'gpu_newton' }, v: tGpu, f: sec },
      { group: 'speed-up', src: 'gpu', calc: get => { const c = get( 'cpu', { job: 'newton', threads: 'cores' } ), g = get( 'gpu', { job: 'gpu_newton' } )
                                                      return c && g && ratio( t1( c ), tGpu( g ) ) } },
    ],
  },
  ot_geogram: {
    note: 'A whole semi-discrete solve, Lebesgue on the unit box, n = 1e5, cold start ( zero weights ), double ( GPU: jitted, `mixed` ), stopped on `max |mass - target| / target <= 1e-6` ( geogram\'s residual measured again by sdot ). Shaded: the fastest on the CPU, and on the GPU.',
    rows: [
      { label: '2D uniform',               m: { case: 'uniform', dim: 2, n: 0 }, gpu: { n: 100000 } },
      { label: '2D clustered ( 5 lines )', m: { case: 'lines_voronoi' } },
      { label: '3D uniform',               m: { case: 'uniform', dim: 3, n: 0 }, gpu: { n: 100000 } },
      { label: '3D clustered ( 4 planes )', m: { case: 'planes_voronoi' } },
    ],
    cols: [
      ...threadCols( 'sdot', { job: 'newton' }, t1, sec ),
      { group: 'sdot', kind: 'gpu', m: { job: 'gpu_newton' }, v: tGpu, f: sec, best: true },
      { group: 'sdot', label: 'iterations / diagrams', kind: 'cpu', m: { job: 'newton', threads: 'cores' }, v: r => r.results, f: its },
      ...threadCols( 'geogram', { job: 'geogram_newton' }, r => r.results, solve, x => x?.converged ? x.t_total_wall : null ),
      { group: 'geogram', label: 'iterations / diagrams', kind: 'cpu', m: { job: 'geogram_newton', threads: 'cores' }, v: r => r.results, f: its },
      { group: 'geogram', label: 'linear solves', kind: 'cpu', m: { job: 'geogram_newton', threads: 'cores' }, v: r => r.results.t_linear, f: sec },
    ],
  },
  gpu_diagram: {
    note: 'ns per dirac, kernel time only.',
    rows: CLOUDS,
    cols: [
      { group: 'float',  kind: 'gpu', m: { job: 'gpu_diagram', kernel: 'float' },  v: nsKernel, f: ns },
      { group: 'double', kind: 'gpu', m: { job: 'gpu_diagram', kernel: 'double' }, v: nsKernel, f: ns },
    ],
  },
  scaling: {
    note: 'A whole solve on the card, `mixed`, uniform diracs, Lebesgue. 1e7 ( `--full` ): an eager call, timed by its kernels.',
    rows: [ 2, 3 ].flatMap( d => [ 1e5, 1e6, 1e7 ].map( n => ( { label: `${ d }D, ${ n.toExponential( 0 ).replace( 'e+', 'e' ) }`, m: { case: 'uniform', dim: d, n } } ) ) ),
    cols: [
      { group: 'total', kind: 'gpu', m: { job: [ 'gpu_newton', 'gpu_n1e7' ] }, v: r => r.results.t_jit_wall ?? r.results.t_eager_kernels ?? r.results.t_total_wall, f: sec },
      { group: 'per dirac', kind: 'gpu', m: { job: [ 'gpu_newton', 'gpu_n1e7' ] }, v: r => ( r.results.t_jit_wall ?? r.results.t_eager_kernels ?? r.results.t_total_wall ) / r.results.n * 1e6, f: mus },
    ],
  },
  dims: {
    note: 'Lebesgue on the unit hypercube, n = 1e4, cold start, all the physical cores, double, one run. 6D: `--full`.',
    rows: [ 2, 3, 4, 5, 6 ].map( d => ( { label: `${ d }D`, m: { dim: d } } ) ),
    cols: [
      { label: 'total', kind: 'cpu', m: { job: [ 'dims', 'dims6' ] }, v: r => r.results.t_total_wall, f: sec },
      { label: 'iterations / diagrams', kind: 'cpu', m: { job: [ 'dims', 'dims6' ] }, v: r => r.results, f: its },
      { label: 'one diagram, per dirac', kind: 'cpu', m: { job: [ 'dims', 'dims6' ] }, v: r => r.results.t_diag / r.results.diagrams / r.results.n * 1e6, f: mus },
    ],
  },
  one_d: {
    note: 'Seconds, 256 semi-discrete transports: n diracs each against an image of 1e4 affine pixels, the inputs already where the computation runs, until the costs are on the host.',
    rows: nRows( [ 1e3, 1e4, 1e5, 1e6 ] ),
    cols: sdotCols( DIRACS ),
  },
  one_d_images: {
    note: 'Seconds, 256 transports between two images of n affine pixels each.',
    rows: nRows( [ 1e3, 1e4, 1e5, 1e6 ] ),
    cols: sdotCols( IMAGES ),
  },
  one_d_threads: {
    note: 'Seconds, over the threads: 256 transports of 1e5 diracs against 1e4 pixels, of two images of 1e5 pixels.',
    rows: [ { label: 'diracs', m: { ...DIRACS, n: 1e5 } }, { label: 'images', m: { ...IMAGES, n: 1e5 } } ],
    cols: [ 1, 8, 32 ].map( t => ( { group: 'threads', label: `${ t }`, merge: 'threads', kind: 'cpu', m: { job: 'one_d', threads: t }, v: wall, f: sec } ) )
      .concat( [ { group: 'threads', label: r => `${ thr( r ) ?? 'all' }`, merge: 'threads', kind: 'cpu', m: { job: 'one_d', threads: 'cores' }, v: wall, f: sec } ] ),
  },
  one_d_pot: {
    note: 'Seconds and median relative error on W2 ( against sdot ), 256 pairs of images of 1e4 affine pixels, in double. POT: each image replaced by m diracs ( the same number on both sides, made beforehand ), one column per pair; on a card, with its jax backend.',
    rows: [ 1e3, 1e4, 1e5, 1e6, 3e6 ].map( m => ( { label: `m = ${ exp0( m ) }`, m: { m } } ) ),
    cols: [
      { group: 'POT, numpy, one thread', label: 'time', kind: 'cpu', m: { job: 'one_d_pot', method: 'pot' }, v: wall, f: sec },
      { group: 'POT, numpy, one thread', label: 'error', kind: 'cpu', m: { job: 'one_d_pot', method: 'pot' }, v: r => r?.results?.error, f: x => x?.toExponential( 1 ) },
      { group: 'POT, torch, all the cores', label: 'time', kind: 'cpu', m: { job: 'one_d_pot_torch', method: 'pot' }, v: wall, f: sec },
      { group: 'POT, jax', kind: 'gpu', m: { job: 'gpu_one_d', method: 'pot' }, v: wall, f: sec },
    ],
  },
  one_d_pot_sdot: {
    note: 'sdot on the same 256 pairs, exact: seconds.',
    rows: [ { label: 'sdot', m: { method: 'sdot', n: 1e4 } } ],
    cols: [
      { group: 'one thread', label: 'time', kind: 'cpu', m: { job: 'one_d_pot', threads: 1 }, v: wall, f: sec },
      { group: 'all the cores', label: 'time', kind: 'cpu', m: { job: 'one_d_pot', threads: 'cores' }, v: wall, f: sec },
      { group: 'sdot', kind: 'gpu', m: { job: 'gpu_one_d', ...IMAGES }, v: wall, f: sec },
    ],
  },
  // the grid page ( `bench_grid.py`, jobs `grid`, `gpu_grid` ): N x N diracs against an image of 512 x 512 affine pixels
  grid: {
    note: 'Seconds, a whole solve from a cold start to `max |mass - target| / target <= 1e-6`: N x N diracs of equal masses against an image of 512 x 512 affine pixels. dedicated: the grid\'s own Newton; generic: the same diracs as a cloud. In brackets: Newton iterations.',
    rows: [ 64, 128, 256, 512, 1024, 2048, 4096 ].map( N => ( { label: `${ N } x ${ N }`, m: { side: N } } ) ),
    cols: [ 'dedicated', 'generic' ].flatMap( solver => [
      { group: solver, label: 'all the cores', kind: 'cpu', m: { job: 'grid', solver, threads: 'cores' }, v: gridSolve, f: gridCell, best: gridBest },
      { group: solver, kind: 'gpu', m: { job: 'gpu_grid', solver }, v: gridSolve, f: gridCell, best: gridBest },
    ] ),
  },
}

// THE CHARTS: how each program scales, one panel per row ( the clouds of the tables ), log-log. A series is a program:
// its CPU runs ( `m`, every thread count found ) make a curve over the threads, and its runs on the cards ( `gpu.m` ) one
// point each, at the card's number of SMs. `v`: the time in ns ( per dirac or for the whole solve ) of a run, null when
// it does not count ( a solve that did not converge ). The charts plot CYCLES, the time times the clock the run measured
// ( `clock_ghz` on the CPU, `sm_clock_ghz` on the card ): a core alone runs faster than 128 busy ones, which times would
// take for a loss of scaling. Without a clock for every point, a chart falls back to the times.
const nsSolve = r => r.results.t_total_wall * 1e9
const nsSolveGpu = r => tGpu( r ) * 1e9
const gridNs = r => r.status === 'PASS' && r.results.converged ? r.results.t_total_wall * 1e9 : null
export const CHARTS = {
  // one diagram of diracs on a grid, over N x N, ONE thread ( CGAL's 2D triangulation is sequential ); the cards: kernel time
  grid_diagram: {
    x: 'n', xLabel: 'diracs ( N x N )', cores: 'one thread', unit: 'per dirac, one diagram at fixed weights, one thread',
    rows: GRID_CASES,
    series: [
      { label: 'dedicated, zones', m: { job: 'grid_dedicated', method: 'zones', threads: 1 }, v: nsSeed, gpu: { m: { job: 'gpu_grid_dedicated', method: 'zones' }, v: nsSeed } },
      { label: 'dedicated, former', color: 0, dash: true, m: { job: 'grid_dedicated', method: 'cert', threads: 1 }, v: nsSeed, gpu: { m: { job: 'gpu_grid_dedicated', method: 'cert' }, v: nsSeed } },
      { label: 'sdot, as a cloud', color: 3, m: { job: 'grid_sdot', threads: 1 }, v: nsSeed, gpu: { m: { job: 'gpu_grid_diagram', kernel: 'double' }, v: nsKernel } },
      { label: 'CGAL', color: 1, m: { job: 'grid_cgal', output: 'measures', threads: 1 }, v: nsSeed },
      { label: 'geogram', color: 2, m: { job: 'grid_geogram', threads: 1 }, v: nsSeed },
    ],
  },
  // the same diagram over the threads, 1024 x 1024 diracs; the cards: the cloud path, kernel time
  grid_diagram_threads: {
    unit: 'per dirac, 1024 x 1024 diracs at fixed weights',
    rows: GRID_CASES.map( r => ( { ...r, m: { ...r.m, n: GRID_N } } ) ),
    series: [
      { label: 'dedicated, zones', m: { job: 'grid_dedicated', method: 'zones' }, v: nsSeed, gpu: { m: { job: 'gpu_grid_dedicated', method: 'zones' }, v: nsSeed } },
      { label: 'sdot, as a cloud', color: 3, m: { job: 'grid_sdot' }, v: nsSeed, gpu: { m: { job: 'gpu_grid_diagram', kernel: 'double' }, v: nsKernel } },
      { label: 'CGAL', color: 1, m: { job: 'grid_cgal', output: 'measures' }, v: nsSeed, flat: true },    // ( its 2D triangulation is sequential )
      { label: 'geogram', color: 2, m: { job: 'grid_geogram' }, v: nsSeed },
    ],
  },
  diagram: {
    unit: 'per dirac',
    rows: CLOUDS,
    series: [
      // from scratch like the others ( the tree, the diagram, its first measures ), then prepared: the next diagrams on the
      // same diracs, which reuse the tree and the neighbours ( what a solver, a Lloyd step or a flow computes ); the cards: kernel time
      { label: 'sdot', m: { job: 'diagram' }, v: r => r.results.ns_per_seed_scratch,
        gpu: { m: { job: 'gpu_diagram', kernel: 'double' }, v: r => r.results.ns_per_seed_scratch_kernel } },
      { label: 'sdot, prepared', color: 0, dash: true, m: { job: 'diagram' }, v: nsSeed, gpu: { m: { job: 'gpu_diagram', kernel: 'double' }, v: nsKernel } },
      { label: 'CGAL', color: 1, m: { job: 'cgal', output: 'measures' }, v: nsSeed },
      { label: 'geogram', color: 2, m: { job: 'geogram' }, v: nsSeed },
    ],
  },
  dual: {
    unit: 'per dirac',
    rows: CLOUDS,
    series: [
      { label: 'sdot', m: { job: 'dual' }, v: nsSeed, gpu: { m: { job: 'gpu_dual' }, v: nsKernel } },
      { label: 'CGAL', m: { job: 'cgal_dual' }, v: nsSeed, flat: true },    // ( its 2D triangulation is sequential )
      { label: 'geogram', m: { job: 'geogram' }, v: triSeed },
    ],
  },
  ot_geogram: {
    unit: 'per solve',
    rows: [
      { label: '2D uniform, 1e5',               m: { case: 'uniform', dim: 2, n: 0 }, gpu: { n: 100000 } },
      { label: '2D clustered ( 5 lines ), 1e5', m: { case: 'lines_voronoi' } },
      { label: '3D uniform, 1e5',               m: { case: 'uniform', dim: 3, n: 0 }, gpu: { n: 100000 } },
      { label: '3D clustered ( 4 planes ), 1e5', m: { case: 'planes_voronoi' } },
    ],
    series: [
      { label: 'sdot', m: { job: 'newton' }, v: nsSolve, gpu: { m: { job: 'gpu_newton' }, v: nsSolveGpu } },
      { label: 'geogram', m: { job: 'geogram_newton' }, v: r => r.results.converged ? nsSolve( r ) : null },
    ],
  },
  // over the number of diracs ( `x: 'n'` ): the CPU on all its cores, each card a curve of its own, in time per dirac
  n_diagram: {
    x: 'n', unit: 'per dirac, the measure of every cell',
    rows: [ { label: '2D uniform', m: { case: 'uniform', dim: 2 } }, { label: '3D uniform', m: { case: 'uniform', dim: 3 } } ],
    series: [
      { label: 'sdot', m: { job: 'n_diagram', threads: 'cores' }, v: r => r.results.ns_per_seed_scratch,
        gpu: { m: { job: 'gpu_n_diagram' }, v: r => r.results.ns_per_seed_scratch_kernel } },
      { label: 'sdot, prepared', color: 0, dash: true, m: { job: 'n_diagram', threads: 'cores' }, v: nsSeed, gpu: { m: { job: 'gpu_n_diagram' }, v: nsKernel } },
      { label: 'CGAL, 32 threads ( its best )', color: 1, m: { job: 'n_cgal', threads: 32 }, v: nsSeed },
      { label: 'geogram', color: 2, m: { job: 'n_geogram', threads: 'cores' }, v: nsSeed },
    ],
  },
  n_newton: {
    x: 'n', unit: 'per dirac, a whole solve',
    rows: [ { label: '2D uniform', m: { case: 'uniform', dim: 2 } }, { label: '3D uniform', m: { case: 'uniform', dim: 3 } } ],
    series: [
      { label: 'sdot', m: { job: 'n_newton', threads: 'cores' }, v: r => nsSolve( r ) / r.results.n,
        gpu: { m: { job: [ 'gpu_newton', 'gpu_n1e7' ] }, // ( an eager run, the 1e7 ones, by its kernels: its wall time counts python's loop and any kernel compiled on the way )
        v: r => ( r.results.t_jit_wall ?? r.results.t_eager_kernels ?? r.results.t_total_wall ) * 1e9 / r.results.n } },
      { label: 'geogram', color: 2, m: { job: [ 'n_geogram_newton', 'n_geogram_newton_1e7' ], threads: 'cores' },
        v: r => r.results.converged ? nsSolve( r ) / r.results.n : null },
    ],
  },
  // over the dimension ( `x: 'dim'`, semi-log ): a panel per quantity ( `v` of the row: two units, two panels )
  dims: {
    x: 'dim', unit: 'n = 1e4, all the cores',
    rows: [ { label: 'A whole solve', v: r => r.results.t_total_wall * 1e9 },
            { label: 'One diagram, per dirac', v: r => r.results.t_diag / r.results.diagrams / r.results.n * 1e9 } ],
    series: [ { label: 'sdot', m: { job: [ 'dims', 'dims6' ] }, v: null } ],
  },
  // the 1D page: the total time of a batch of 256 problems, over their size; the host on all its cores, each card a curve
  one_d: {
    x: 'n', xLabel: 'diracs per problem', total: true, unit: 'for 256 transports against images of 1e4 pixels',
    rows: [ { label: '256 semi-discrete transports', m: DIRACS } ],
    series: [ { label: 'sdot', m: { job: 'one_d', threads: 'cores' }, v: wall9, gpu: { m: { job: 'gpu_one_d' }, v: wall9 } } ],
  },
  one_d_images: {
    x: 'n', xLabel: 'pixels per image', total: true, unit: 'for 256 pairs of images',
    rows: [ { label: '256 transports between two images', m: IMAGES } ],
    series: [ { label: 'sdot', m: { job: 'one_d', threads: 'cores' }, v: wall9, gpu: { m: { job: 'gpu_one_d', method: 'sdot' }, v: wall9 } } ],
  },
  one_d_threads: {
    unit: 'for 256 problems of 1e5 diracs ( or pixels )',
    rows: [ { label: 'Diracs against an image', m: { job: 'one_d', ...DIRACS, n: 1e5 } }, { label: 'Two images', m: { job: 'one_d', ...IMAGES, n: 1e5 } } ],
    series: [ { label: 'sdot', m: {}, v: wall9, gpu: { m: { job: 'gpu_one_d' }, v: wall9 } } ],
  },
  // the grid page: one curve per path over the number of diracs, the host on all its cores, each card a curve
  grid: {
    x: 'n', xLabel: 'diracs ( N x N )', total: true, unit: 'for a solve against an image of 512 x 512 affine pixels',
    rows: [ { label: 'Diracs on a grid', m: {} } ],
    series: [
      { label: 'dedicated', m: { job: 'grid', solver: 'dedicated', threads: 'cores' }, v: gridNs, gpu: { m: { job: 'gpu_grid', solver: 'dedicated' }, v: gridNs } },
      { label: 'generic', color: 1, m: { job: 'grid', solver: 'generic', threads: 'cores' }, v: gridNs, gpu: { m: { job: 'gpu_grid', solver: 'generic' }, v: gridNs } },
    ],
  },
  // a solve of 1024 x 1024 diracs over the threads; the cards at their SMs
  grid_threads: {
    unit: 'per solve, 1024 x 1024 diracs against an image of 512 x 512 affine pixels',
    rows: [ { label: '1024 x 1024 diracs', m: { side: 1024 } } ],
    series: [
      { label: 'dedicated', m: { job: 'grid', solver: 'dedicated' }, v: gridNs, gpu: { m: { job: 'gpu_grid', solver: 'dedicated' }, v: gridNs } },
      { label: 'generic', color: 1, m: { job: 'grid', solver: 'generic' }, v: gridNs, gpu: { m: { job: 'gpu_grid', solver: 'generic' }, v: gridNs } },
    ],
  },
  // AGAINST DISCRETE-DISCRETE SOLVERS ( `performance-discrete.md`, data: `bench/discrete_page.py` ). `l1`, `l03`: the
  // fastest setting of a swept solver whose map error is at most 1 ( 0.3 ) spacing
  discrete_n: {
    machine: 'discrete', x: 'n', xLabel: 'diracs', total: true, cores: false, unit: 'of one solve, 2D, in double',
    rows: [ { label: 'H100', m: { dim: 2, device: 'h100' } }, { label: '24 CPU cores ( Xeon 8468 )', m: { dim: 2, device: 'cpu24' } } ],
    series: [
      { label: 'sdot', m: { method: 'sdot' }, v: wall9 },
      { label: 'GeomLoss, map to 1 spacing', color: 1, dash: true, m: { method: 'geomloss', pick: 'l1' }, v: wall9 },
      { label: 'GeomLoss, map to 0.3 spacing', color: 1, m: { method: 'geomloss', pick: 'l03' }, v: wall9 },
      { label: 'POT sinkhorn_log, map to 1 spacing', color: 3, m: { method: 'sinkhorn', pick: 'l1' }, v: wall9 },
    ],
  },
  discrete_dim: {
    machine: 'discrete', x: 'dim', cores: false, unit: 'of one solve ( sdot: on the card up to 3D, on 16 CPU threads after )',
    rows: [ 1e4, 1e5 ].map( n => ( { label: `n = ${ exp0( n ) }`, m: { n, ratio: 1, pick: undefined } } ) ),
    series: [
      { label: 'sdot', m: { method: 'sdot', pick: 'exact' }, v: wall9 },
      { label: 'GeomLoss, fastest setting', color: 1, m: { method: 'geomloss', device: 'gpu', pick: 'fastest' }, v: wall9 },
    ],
  },
  // POT against sdot: the time over the relative error on W2 ( `x: 'error'` ), in double; sdot, exact, is a level ( `exact` ),
  // one per thread count and one on the card
  one_d_pot: {
    cuda: 'one_d_pot',
    x: 'error', xLabel: 'relative error on W2', cores: false, unit: '256 pairs of images of 1e4 pixels, in double',
    rows: [ { label: '{cpu}', m: IMAGES }, { label: '{card}', m: IMAGES, on: 'gpu' } ],
    series: [
      { label: 'sdot, one thread', exact: true, m: { job: 'one_d_pot', method: 'sdot', threads: 1 }, v: wall9 },
      { label: 'sdot, all the cores ( the card )', exact: true, color: 2, m: { job: 'one_d_pot', method: 'sdot', threads: 'cores' }, v: wall9,
        card: { m: { job: 'gpu_one_d', n: 1e4, method: 'sdot', m: undefined } } },
      { label: 'POT, numpy ( one thread )', color: 1, m: { job: 'one_d_pot', method: 'pot' }, v: potTime },
      { label: 'POT, torch on all the cores ( jax on the card )', color: 1, dash: true, m: { job: 'one_d_pot_torch', method: 'pot' }, v: potTime,
        card: { m: { job: 'gpu_one_d', method: 'pot' }, v: potTime } },
    ],
  },
}
