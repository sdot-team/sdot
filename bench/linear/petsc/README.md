# PETSc's solvers on sdot's linear systems ( 2026-11-25 )

What PETSc 3.26 ( conda-forge: hypre 3.2, MUMPS, SuperLU_DIST, CHOLMOD; MPI, double ) does on the systems of sdot's Newton solves,
against sdot's multigrid ( `Multigrid.h` ) and Eigen's Cholesky. `dump_systems.py` writes the systems ( the card's, `SDOT_CARD_LIN_DUMP` ),
`petsc_bench.py` runs the solvers ( `petsc_worker.py` under `mpiexec`, `linref.cpp` for sdot's, on the same cores ); each run
prints its table and keeps it in `rows.jsonl` ( not `results.jsonl`: errand's own name ).

    errand run --env lmo-jax --cpus 4 --ram 8G sdot-ffi/bench/linear/petsc/dump_systems.py case=uniform dim=3 n=100000 out=/data/petsc-systems
    errand run -o --env n14-petsc sdot-ffi/bench/linear/petsc/petsc_bench.py systems=/workdir2/hugo.leclerc/petsc-systems stage=seq rebuild=1 procs=8,32

The environments `n14-petsc` and `lmo-petsc` are in `~/Projects/errand-conf.py`. The systems are kept in `lmo:/data/petsc-systems` and
`node14:/workdir2/hugo.leclerc/petsc-systems` ( 1.9 GB ). Six cases: uniform 1e5 and 1e6 in 2D and 3D, `lines_voronoi`, `planes_voronoi`.

## A whole Newton solve's linear systems ( s; node14, EPYC 7763; residual 1e-6 )

| case | cores | sdot ( mg, or chol ) | best PETSc | |
|---|---:|---:|---:|---|
| 2D 1e5 | 1 | 1.24 ( chol ) | 0.71 | CHOLMOD |
| 2D 1e5 | 8 / 32 / 64 | 0.40 / 0.22 / 0.22 | 0.22 / 0.11 / 0.11 | BoomerAMG / GAMG |
| 2D lines | 1 | 1.59 ( chol ) | 1.45 | CHOLMOD |
| 2D lines | 8 / 32 / 64 | 1.44 / 0.76 / 0.72 | 0.58 / 0.30 / 0.31 | BoomerAMG |
| 2D 1e6 | 1 | 22.6 | 14.0 | BoomerAMG ( HMIS, agg 1 ) |
| 2D 1e6 | 8 / 32 / 64 / 128 | 4.58 / 3.09 / 3.05 / 4.96 | 1.75 / 0.68 / 0.49 / 0.34 | BoomerAMG ( HMIS, agg 1 ) |
| 3D 1e5 | 1 | 1.04 | 1.67 | BoomerAMG |
| 3D 1e5 | 8 / 32 / 64 | 0.38 / 0.28 / 0.26 | 0.27 / 0.096 / 0.080 | CG + block-Jacobi ICC(0) |
| 3D planes | 1 | 1.90 | 2.97 | BoomerAMG |
| 3D planes | 8 / 32 / 64 | 0.66 / 0.49 / 0.44 | 0.56 / 0.21 / 0.16 | BoomerAMG, then ICC(0) |
| 3D 1e6 | 1 | 13.4 | 22.4 | BoomerAMG ( HMIS, agg 1 ) |
| 3D 1e6 | 8 / 32 / 64 / 128 | 4.00 / 2.74 / 2.45 / 4.27 | 2.85 / 1.29 / 1.11 / 0.53 | BoomerAMG, ICC(0) at 128 |

Notes. The `sdot` columns at 1 core take the best of mg and Cholesky ( 2D, where Cholesky converges fast enough ); otherwise mg.
"Best PETSc" is the best of about 10 finalists, each with ( `rebuild=4` ) and without ( `rebuild=1` ) preconditioner reuse; the choice
differs by case. 1e6 rows with reuse are one repetition. PETSc's assembly from our CSR is not counted ( 0.03-0.17 s at 1e6 ).

## Follow-up: the classical coarsening in sdot's multigrid ( 2026-11-26 )

What BoomerAMG does better was brought into `Multigrid.h` ( `Mg::classical`, now the default; the tree packets stay behind
`classical = false`, `LinearOptions::mg_classical = 0` ): strength `theta = 0.25`, PMIS, extended+i interpolation truncated to 3 entries,
the fused Galerkin product, the outer CG, the Chebyshev smoother and the reuse of the hierarchy unchanged. Whole Newton sequences, s, node14:

| case | cores | packets ( old default ) | classical ( new ) | best PETSc |
|---|---:|---:|---:|---:|
| 2D 1e5 | 1 | 1.54 ( Cholesky 1.24 ) | **0.64** | 0.71 |
| 2D 1e5 | 8 / 32 / 64 | 0.37 / 0.21 / 0.20 | **0.20 / 0.11 / 0.105** | 0.22 / 0.11 / 0.11 |
| 2D lines | 1 | 6.2 ( Cholesky 1.59 ) | 1.93 | 1.45 |
| 2D lines | 8 / 32 / 64 | 1.37 / 0.75 / 0.71 | **0.51 / 0.29 / 0.28** | 0.58 / 0.30 / 0.31 |
| 2D 1e6 | 1 | 22.4 | **6.8** | 14.0 |
| 2D 1e6 | 8 / 32 / 64 | 4.19 / 2.90 / 2.85 | 1.82 / 1.03 / 0.97 | 1.75 / 0.68 / 0.49 |
| 3D 1e5 | 1 | 1.06 | 1.11 | 1.67 |
| 3D 1e5 | 8 / 32 / 64 | 0.35 / 0.28 / 0.27 | 0.33 / 0.21 / 0.21 | 0.27 / 0.096 / 0.080 |
| 3D planes | 1 | 1.95 | 2.00 | 2.97 |
| 3D planes | 8 / 32 / 64 | 0.64 / 0.51 / 0.48 | 0.57 / 0.35 / 0.33 | 0.56 / 0.21 / 0.16 |
| 3D 1e6 | 1 | 13.5 | 13.4 | 22.4 |
| 3D 1e6 | 8 / 32 / 64 | 3.39 / 2.43 / 2.35 | 3.11 / 1.70 / 1.48 | 2.85 / 1.29 / 1.11 |

The "packets" column is today's rerun: the allocation without zeroing ( `MgNoInit` ) and the early freeing made them a little faster than in
the first table. "Best PETSc" is the first table's, the best configuration per cell. 3 repetitions everywhere; the residual reached is 1e-6 in all.

* **Iterations**: 8 to 11 per system with one smoothing step, 6 to 8 with three ( packets 19 to 44; BoomerAMG 6 to 8 ). Over a sequence with `rebuild = 4`: 2D 1e6 59 against 191, lines 236 against 590.
* **The reuse works** with the classical hierarchy ( fine level re-pointed, coarse ones kept ): `rebuild = 1` is 1.1 to 2x slower on whole
  sequences. `rebuild = 8` is better still in 3D ( 3D 1e6, 32 cores: 1.45 against 1.71 ) but loses on the lines ( 350 iterations against 167 ):
  4 stays.
* **Smoothing**: one Chebyshev step ( `nu = 1` ) in 2D too ( 2D 1e6, one core: 6.8 s against 9.4 for 3 steps ).
* **Not kept**: HMIS ( Ruge-Stuben first pass in blocks of 8192 ranks before PMIS ): same iterations, denser levels, slower setup ( removed ).
  `pmax = 4` ( BoomerAMG's ): up to one iteration less, a setup 15-25 % dearer. `theta = 0.5`: more iterations in 2D.
* **The setup** decides in 3D: on one system at 1e6, 1 core, it is 3.2 s against a 0.9 s solve. Two fixes made it scale: the Galerkin product
  without storing `A P` ( 3D 1e6, 32 cores: 0.64 -> 0.42 s ), and arrays allocated without zeroing ( a sequential pass over hundreds of MB ).
  Most of what is left is the extended+i interpolation and the Galerkin product, which gain 2 to 4x from 1 to 8 cores where hypre's whole setup gains 5x ( 3D 1e5 ).
* **Memory**: the peak of a solve ( one system, 8 threads ) is 30 to 45 % higher: 2D 1e6 292 -> 414 MB, 3D 1e6 553 -> 806 MB ( 3D 1e5 56 -> 83 ). It
  grows with the threads ( dense accumulators per thread: 2D 1e6, 32 threads 490 MB ). Each level and `P` are compacted and their doubles freed
  as soon as the next level is built.
* **Still behind PETSc** at 32-64 cores in 2D 1e6 ( 0.97 against 0.49 ) and in 3D 1e5 / planes ( 2x ): setup scaling, and ICC(0) in 3D, not tried.
* **An aggressive first level** ( BoomerAMG's `agg_nl 1`: PMIS again among the C points over strong paths of length 2, multipass interpolation;
  `Mg::agg_levels`, `LinearOptions::mg_agg`, bench `agg=1` ) was ported and measured; it stays OFF. One system, 8 threads: the setup about halved
  ( 3D 1e6 1.01 -> 0.55 s, one path ), the peak memory 811 -> 467 MB in 3D 1e6 ( 351 with one path instead of two, below the packets' 577 ), 420 -> 329 in 2D 1e6.
  But the iterations double or triple ( 3D 8-9 -> 20-30; lines 11 -> 39 with two paths, 90 with one ), where BoomerAMG keeps 10 with its hybrid
  Gauss-Seidel. Whole sequences, the hierarchy serving 4 solves: level in 3D 1e6 on 1 and 8 cores ( 14.8 / 3.9 s against 14.7 / 3.8 ), +13 % at 32,
  1.2 to 2.3x slower in 2D and on the lines. Variants tried: one or two paths, `agg_pmax` 3 / 4 / 6, two aggressive levels, `nu = 2`, an extended+i first pass in
  the multipass: none wins on whole sequences. These last sequences ran while node14 was shared outside errand ( load 40-57, recorded per line
  in `rows.jsonl` since ): only their ratios are kept, not their times.
* `sdot-ffi/tests/test_SdotPlanNd.py`: 38 passed on the Mac ( 26 card tests skipped, no CUDA ).

The bench takes `sdot-mg:key=value` ( `linref.cpp`: `nu`, `cheb`, `theta`, `pmax`, `rebuild`, `recycle`, `stop`, `cstop`, `pack`, `classical`,
`hmis`, `fused` ) and prints the levels and the time of each phase of the setup.

## Follow-up: CG + block-Jacobi IC(0), and the thread pool ( 2026-11-26 )

PETSc's winner at 32+ cores in 3D 1e5 ( CG + bjacobi + ICC(0) ) was written in `Multigrid.h` ( `Mg::icc`, `LinearOptions::mg_icc`: the multigrid's
outer CG, its cycle replaced by an incomplete `L D L^t` without fill per block of consecutive tree ranks, blocks in parallel, refactorized at every
solve ). Same iterations as PETSc ( 3D 1e5 at 32 cores: 524 against 480-640 ), same time per iteration on one core ( 3D 1e6: 41 ms against 46 ),
but 5x slower at 32 cores ( 8.3 ms against 1.8 ). Not the storage: a float factor with 32-bit indices changed nothing. PETSc's `-log_view`
( `opts=-log_view` keeps it beside the rows ), against our timers ( `cg_matvec`, `cg_precond`, `cg_vectors` in `profile()` ), 3D 1e6, per call:

| | 1 core | 8 | 32 |
|---|---:|---:|---:|
| matrix-vector product, PETSc / ours | 15.6 / 15.0 ms | 1.96 / 3.8 | 0.78 / 4.6 |
| triangular solves, PETSc / ours | 24.0 / 23.3 | 2.95 / 4.0 | 0.79 / 2.4 |

**THE CAUSE WAS LOOM'S THREAD POOL.** A launch hands its virtual threads ( contiguous slices of the arrays ) to whichever thread is free first:
from one launch to the next a slice moves from core to core, and what the last iteration left in that core's caches ( L2, and the L3 of
its group of 8 cores: 256 MB per socket on node14 ) is lost; PETSc's ranks always touch the same piece. A mode of the pool,
`SDOT_AFFINE_THREADS=1` ( `loom/cpp/runtime/cpu_thread_pool.cpp`, uncommitted; THE DEFAULT since, `=0` for the old claiming ): worker `w` first runs the virtual threads
`w`, `w + W`, ..., then takes those still free ( a worker preempted by another process is not waited for: without that stealing, the 64-thread
runs, which fill the allocation, took 3-8x longer ). 3D 1e6 at 32 threads: IC(0) 8.3 -> 2.2 ms per iteration ( matvec 4.6 -> 1.0, solves 2.4 -> 0.9 ).

Whole sequences, s, node14 ( slurm allocation of 64 cores, load < 18 ), pool as it is -> affinity then stealing; 1 core unchanged:

| case | 8 | 32 | 64 | best PETSc 32 / 64 |
|---|---:|---:|---:|---:|
| 2D 1e5 | 0.207 -> 0.190 | 0.107 -> 0.092 | 0.106 -> 0.084 | 0.11 / 0.11 |
| 2D lines | 0.509 -> 0.490 | 0.283 -> 0.226 | 0.276 -> 0.268 | 0.30 / 0.31 |
| 2D 1e6 | 1.81 -> 1.61 | 1.05 -> **0.61** | 0.97 -> **0.51** | 0.68 / 0.49 |
| 3D 1e5 | 0.337 -> 0.326 | 0.216 -> 0.188 ( IC(0) 0.136 ) | 0.194 -> 0.171 ( IC(0) 0.149 ) | 0.096 / 0.080 |
| 3D planes | 0.553 -> 0.545 | 0.340 -> 0.310 ( IC(0) 0.294 ) | 0.321 -> 0.284 | 0.21 / 0.16 |
| 3D 1e6 | 2.95 -> 2.74 | 1.71 -> **1.10** | 1.52 -> **1.04** | 1.29 / 1.11 |

* With the pool kept affine, the multigrid matches or beats PETSc's best per cell in 2D and in 3D 1e6; IC(0) beats it in 3D 1e5 at 32-64
  threads ( still 1.4-1.9x behind PETSc there ), and on the planes at 32 ( barely ). Everywhere else IC(0) takes 10-15x more iterations: off.
* The pool's mode is a choice for loom: every kernel of sdot runs on it ( sweeps, assembly ), and the claiming was chosen for XLA's concurrent
  launches and late workers ( kept: the stealing ). Not measured beyond these solvers.
* At 64 threads the allocation straddles both sockets ( one NUMA domain each ) while `linref` loads the systems on one thread.

**Whole sdot solves** ( `bench/bench_newton.py --pool=claimed|affine`, env `n14s-numpy`: node14 whole, kernels compiled from the sources,
best of 3; s, claimed -> affine ): the affine pool is never slower ( ratios 0.89 to 1.01 ), and gains 2-11 % at 32-64 threads -- 2D 1e6 3.12 -> 2.90
( 32 ) and 2.67 -> 2.44 ( 64 ), linear part 1.01 -> 0.84 and 0.95 -> 0.74; 2D 1e5 0.434 -> 0.388 ( 32 ); 3D 1e6 7.69 -> 7.43, 5.59 -> 5.44; 3D 1e5,
lines, planes -2 to -5 %; level at 8 threads. The diagrams, the assembly and the tree do not move: only the linear part gains, less than on the
extracted systems ( -17 % against -42 %, 2D 1e6 at 32 ): probably the diagrams between two solves flush the caches, and `bench_newton` pins its
threads on the FIRST cores ( 32 threads: 4 groups of 8 cores, 128 MB of L3 ) where the linear bench spreads them over the socket ( 256 MB ).

node14 is back in slurm since 2026-11-26: `n14-petsc` asks for an allocation of 64 cores held warm 30 min ( `keep_alive` ), and the bench pins
its processes inside the cores slurm gives ( `sched_getaffinity` ). The allocations started without waiting; runs of 10-15 min as before.
The bench's `affine=0` sets `SDOT_AFFINE_THREADS=0` for sdot's runs ( the old pool ).

## What was tried

* **Configurations at 1e5 and 1e6, one system**: 32 of them ( Jacobi, SOR, ICC(0/1), ASM; GAMG in 14 variants; BoomerAMG in 8; CHOLMOD,
  MUMPS, MUMPS-BLR, SuperLU_DIST, PETSc's own Cholesky ). The winners are BoomerAMG with HMIS + ext+i, `P_max 4`, with or without one
  aggressive level; GAMG is level with them at 2D 1e5, up to 50 % behind at 2D 1e6.
* **Iterations per system** ( 2D 1e6 ): sdot's mg 44, GAMG 20-30, BoomerAMG HMIS 8 ( 2D lines, where sdot's takes 43: 8 against 43 ).
* **sdot's mg scales worse**: from 1 to 32 threads, 2D 1e6 gains x7 ( BoomerAMG x21 ); beyond 64 cores it gets slower ( x128: 4.96 s ).
* **The preconditioner kept several solves** ( as sdot does ): with PETSc it is worse than rebuilding at every system ( BoomerAMG, 2D 1e6: 8, 17, 24, 29 iterations
  on the first four systems ). Probably because the whole preconditioner is frozen where sdot re-points its fine level ( not tested ). At 32 cores and
  more GAMG at 2D 1e5 gains from the reuse; elsewhere the best is `rebuild = 1`.
* **Direct**: CHOLMOD's supernodal factorization is about twice as fast as Eigen's LDLT in 2D 1e5 on one core; in 3D it does not matter ( 2-3 s against a
  multigrid's 0.3 at 1e5; 32-47 s per system and 13 GB at 1e6 ). On the 2D lines the gain over Eigen is 10 %.
* **Memory** ( one system, 1e6 2D ): 8 ranks 430-570 MB, sdot 501; 32 ranks 900-1000 against 553 ( about 20 MB more per MPI rank ).
* **GPU, lmo's 2080 Ti**, GAMG `aijcusparse`, whole sequence: 0.38 s ( 2D 1e5; sdot's card multigrid 0.10 ), 2.5 ( 2D 1e6; 0.60 ), 1.2
  ( 2D lines; 0.30 ), 0.73 ( 3D planes; 0.22 ), 0.45 ( 3D 1e5; 0.11 ). 3D 1e6: default GAMG 9.1 s, Jacobi 4.1, sdot's 1.18; GAMG `agg0` and `cheb3` failed there
  ( error, 150 s timeout ), as did `gamg-pin` and `gamg-thr0` on the lines ( timeouts, not explained ); Jacobi does not converge in 5000 iterations on the lines nor at 2D 1e6.
  The setup is most of GAMG's time. conda's hypre has no CUDA: BoomerAMG on the card was not tried, and no PETSc built for it.

## Caveats

The systems are those of a card solve ( double kernel ); the target is Lebesgue on the box, seeds uniform, lines, planes: no other density.
PETSc is conda's generic x86-64 build, sdot's solvers are compiled `-march=native`. PETSc is MPI only: in a process of sdot's, none of these speeds
is reached without `mpiexec`; the times say what the methods are worth, not what a drop-in replacement would give. The best of several configurations is picked per
cell of the table, which favours PETSc over a single fixed choice; `hypre-hmis-agg1` alone is within
1.4x of the best at 8 to 64 cores in 2D and at 3D 1e6, but 2 to 3x behind ICC(0) at 3D 1e5 from 32 cores.
