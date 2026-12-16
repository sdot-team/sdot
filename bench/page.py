"""THE BENCHMARKS OF THE DOCUMENTATION ( `docs/guide/performance.md` ), on any machine errand reaches.

    cd ~/Projects                                           # the errand root ( where the environments are declared )
    python3 sdot-ffi/bench/page.py lmo-numpy lmo-jax        # the CPU suite in lmo-numpy, the GPU one in lmo-jax
    python3 sdot-ffi/bench/page.py n22-jax --name n22-a6000 # both suites in one environment ( the CPU one with --device=cpu )
    python3 sdot-ffi/bench/page.py lmo-numpy --only diagram,cgal --quick   # a smoke run of two jobs
    python3 sdot-ffi/bench/page.py xyz-numpy --threads=1,8,-1             # 1, 8 threads and all the cores ( one more column each )
    python3 sdot-ffi/bench/page.py --collect lmo-numpy lmo-jax             # rewrite the results file only

    # a cluster ( Jean Zay ): the same, from here; each job is one errand run there, in an allocation of its own
    python3 sdot-ffi/bench/page.py jz-h100-img --name jz-h100 --threads=1,8,-1 --time 0:20:00

page.py launches and waits: it computes nothing itself, and needs nothing but Python's standard library and `errand` on
the PATH ( launch it from a terminal that stays open, or `caffeinate -i` on the Mac: a job whose connection is lost goes on
over there, `errand attach ID` brings it back, and `--collect` then reads it ).

The CPU kernels are compiled for the machine ( `--kernels=compile` ), not served from the catalogue. An environment can
run the `cpu` jobs ( any: they get `--device=cpu`, so an environment with a card computes them on the CPU ) and, when its
driver runs on the card ( jax with `cuda` ), the `gpu` ones; each kind runs in the FIRST environment listed that can run
it, so one environment with a card runs everything. `--kind` keeps one kind only. Every job is one
`errand run -o -x --grid=, -n sdot-page:<stamp>:<job> bench_*.py::* ...` ( `-x`: the machine to itself, waiting its turn ),
its runs recorded by errand under `errand-outputs/runs/sdot-ffi/bench/bench_*.py/<entry>/`, the label ( `--quick`:
`sdot-page-quick:...` ) saying which batch and which job each run belongs to.

The results land in `docs/guide/bench/<name>.json` ( `<name>`: `--name`, by default the prefix of the first environment,
`lmo` for `lmo-numpy` ), which the page reads. Rows of an environment replace the rows of the same environment already in
the file, so the CPU and the GPU suites of one machine can run at different times; within an environment, each job comes
from the last batch that ran it, so `--only` reruns a few jobs without losing the others; a job whose runs are no longer recorded
keeps the rows the file has ( errand's store is a cache: the file is the record ). ( The records of before errand's
Go rewrite, `runs/sdot-page/`, are in `~/Projects/archives/runs/sdot-page`; the files of `docs/guide/bench/` made from them
keep their rows until a batch of the same environment replaces them. )

`--quick`: small sizes and one repetition, to check that everything runs ( the file is written to `<name>-quick.json`,
which the page ignores ). `--full`: also the long rows ( 6D, 1e7 on the card ).

The CGAL and geogram jobs run programs built on the machine: before them, `build_baselines.py` builds what is missing or
out of date ( into `~/.cache/sdot/`, the libraries in a micromamba environment of their own; `--no-build` skips it ). A
program that cannot be built makes its rows failed, and the page shows a dash.

= On a new machine

1. A `Machine( ... )` line in `~/Projects/errand-conf.py` ( its prefix, say `xyz`, names the environments `xyz-numpy`, `xyz-jax` ),
   then `errand setup --env xyz-numpy` ( or `xyz-jax` alone for a card: it runs both suites ).
2. `python3 sdot-ffi/bench/page.py xyz-numpy --quick`: every job, small, in a few minutes ( `docs/guide/bench/xyz-quick.json` ).
3. `python3 sdot-ffi/bench/page.py xyz-numpy xyz-jax`: the page's numbers, `docs/guide/bench/xyz.json`. The page shows every
   machine of `docs/guide/bench/` ( `bench.data.js` ), side by side.

The clouds of the lines / planes cases are files ( `bench/cases/`, not in git, copied by errand with the rest of the tree
): `cases.py` says where else they are looked for.
"""

import argparse
import ast
import datetime
import functools
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path( __file__ ).resolve().parent
DOCS = HERE.parent / "docs" / "guide" / "bench"

BASELINES = { "cgal", "geogram" }      # the benches whose programs `build_baselines.py` builds on the machine
FILES = { "diagram": "bench_diagram.py", "newton": "bench_newton.py", "sequence": "bench_sequence.py", "cgal": "bench_cgal.py", "geogram": "bench_geogram.py",
          "one_d": "bench_1d.py", "grid": "bench_grid.py", "grid_diagram": "bench_grid_diagram.py" }

# the clouds of `bench_diagram` / `bench_cgal` / `bench_geogram` ( a list of runs: one errand call each, a comma is a matrix )
CLOUDS = [
    "--case=uniform --dim=2",
    "--case=uniform --dim=3",
    "--case=lines_voronoi,lines_equal,planes_voronoi,planes_equal",
]
DENSITIES = [
    "--case=image --reps=1",
    "--case=gauss4 --sigma=0.02 --reps=1",
]

# the diagrams of diracs on a grid: the grid cases of `cases.py` ( weights 0, mild, sharp ), N = 256 .. 2048
GRID_CASES = "--case=grid_voronoi,grid_sines,grid_sharp"
GRID_NS = "--n=65536,262144,1048576"
GRID_TS = "2,4,8,16,32,64,96"                            # ( the thread counts between 1 and all the cores, at 1024 x 1024 )

# the sizes of the scaling with the number of diracs
NS = "1000,10000,100000,1000000,10000000"
N1D  = "1000,10000,100000,1000000"           # 1D: the diracs ( or the pixels ) of each of the 256 problems
MPOT = "1000,3000,10000,30000,100000,300000,1000000,3000000"   # 1D: POT's diracs per image

# job -> ( kind, bench, [ runs ], level ). level: `default` or `full`. `{T}`: the thread counts of `--threads` ( default 1 and
# the physical cores, -1 ); the others run on all the cores.
JOBS = {
    # ---------------------------------------------------------------------------------------------------- the CPU
    "diagram":    ( "cpu", "diagram",  [ c + " --threads={T}" for c in CLOUDS ], "default" ),
    "cgal":       ( "cpu", "cgal",     [ c + " --output=measures --threads={T}" for c in CLOUDS ], "default" ),
    "geogram":    ( "cpu", "geogram",  [ c + " --threads={T}" for c in CLOUDS ], "default" ),
    # the exact dual: sdot's `dual()`, CGAL's triangulation ( geogram's is the `triangulation` half of the job `geogram` )
    "dual":       ( "cpu", "diagram",  [ c + " --threads={T} --output=dual" for c in CLOUDS ], "default" ),
    "cgal_dual":  ( "cpu", "cgal",     [ "--case=uniform --dim=2 --output=triangulation",
                                         "--case=lines_voronoi,lines_equal --output=triangulation",
                                         "--case=uniform --dim=3 --output=triangulation --threads={T}",
                                         "--case=planes_voronoi,planes_equal --output=triangulation --threads={T}" ], "default" ),
    "geogram_newton": ( "cpu", "geogram", [ "--case=uniform --dim=2,3 --level=newton --threads={T}",
                                            "--case=lines_voronoi,planes_voronoi --level=newton --threads={T}" ], "default" ),
    "sequence":   ( "cpu", "sequence", [ "--case=uniform --dim=2,3 --method=rings,calls,walk --threads={T}",
                                         "--case=lines_voronoi,planes_voronoi --method=rings,calls,walk --threads={T}" ], "default" ),
    "newton":     ( "cpu", "newton",   [ "--case=uniform --dim=2,3 --threads={T} --step=auto",       # ( every count: the comparison with geogram )
                                         "--case=lines_voronoi,planes_voronoi --threads={T} --step=auto",
                                         *[ d + " --threads=-1 --step=auto" for d in DENSITIES ] ], "default" ),
    # the number of diracs, on all the cores: every library, a diagram and a solve
    "n_diagram":  ( "cpu", "diagram",  [ f"--case=uniform --dim=2,3 --n={ NS } --threads=-1" ], "default" ),
    "n_cgal":     ( "cpu", "cgal",     [ f"--case=uniform --dim=2,3 --n={ NS } --output=measures --threads=32" ], "default" ),   # ( its best: TBB slows down across sockets )
    "n_geogram":  ( "cpu", "geogram",  [ f"--case=uniform --dim=2,3 --n={ NS } --threads=-1" ], "default" ),
    "n_newton":   ( "cpu", "newton",   [ f"--case=uniform --dim=2,3 --n={ NS } --threads=-1 --reps=1 --step=auto" ], "default" ),
    "n_geogram_newton": ( "cpu", "geogram", [ f"--case=uniform --dim=2,3 --n=1000,10000,100000,1000000 --level=newton --threads=-1 --reps=1" ], "default" ),
    "n_geogram_newton_1e7": ( "cpu", "geogram", [ "--case=uniform --dim=2,3 --n=10000000 --level=newton --threads=-1 --reps=1" ], "full" ),
    "dims":       ( "cpu", "newton",   [ "--case=uniform --dim=2,3,4,5 --n=10000 --threads=-1 --reps=1" ], "default" ),
    "dims6":      ( "cpu", "newton",   [ "--case=uniform --dim=6 --n=10000 --threads=-1 --reps=1" ], "full" ),
    # ---------------------------------------------------------------------------------------------------- the card
    "gpu_diagram": ( "gpu", "diagram", [ "--case=uniform --dim=2 --kernel=float,double",
                                         "--case=uniform --dim=3 --kernel=float,double",
                                         "--case=lines_voronoi,lines_equal,planes_voronoi,planes_equal --kernel=float,double" ], "default" ),
    "gpu_dual":    ( "gpu", "diagram", [ "--case=uniform --dim=2 --kernel=double --output=dual",
                                         "--case=uniform --dim=3 --kernel=double --output=dual",
                                         "--case=lines_voronoi,lines_equal,planes_voronoi,planes_equal --kernel=double --output=dual" ], "default" ),
    "gpu_n_diagram": ( "gpu", "diagram", [ f"--case=uniform --dim=2,3 --n={ NS } --kernel=float" ], "default" ),
    "gpu_newton":  ( "gpu", "newton",  [ "--case=uniform --dim=2,3 --n=1000,10000,100000,1000000 --kernel=mixed --jit=yes --step=auto",
                                         "--case=lines_voronoi,planes_voronoi --kernel=mixed --jit=yes --step=auto",
                                         *[ d + " --kernel=mixed --jit=yes --step=auto" for d in DENSITIES ] ], "default" ),
    "gpu_n1e7":    ( "gpu", "newton",  [ "--case=uniform --dim=2,3 --n=10000000 --kernel=mixed --jit=no --reps=1 --step=auto" ], "full" ),

    # the 1D page ( `bench_1d.py` ): batches of 256 problems in double, all the cores ( and over the threads at n = 1e5 ).
    # sdot in a numpy environment ( POT in numpy there, in torch in a torch one; on a card, in the environment's framework )
    "one_d":       ( "cpu", "one_d", [ f"--problem=diracs,images --n={ N1D } --threads=-1 --reps=2",
                                       "--problem=diracs,images --n=100000 --threads=1,2,4,8,16,32,64 --reps=1" ], "default" ),
    # POT on 256 pairs of images of 1e4 pixels discretized alike ( m diracs each ): POT on numpy against sdot on one thread,
    # POT on torch against sdot on all the cores
    "one_d_pot":   ( "cpu", "one_d", [ "--problem=images --n=10000 --threads=1,-1 --reps=2",
                                       f"--problem=images --method=pot --n=10000 --m={ MPOT } --threads=1 --reps=1" ], "default" ),
    "one_d_pot_torch": ( "cpu", "one_d", [ f"--problem=images --method=pot --backend=torch --n=10000 --m={ MPOT } --threads=-1 --reps=1" ], "default" ),
    "gpu_one_d":   ( "gpu", "one_d", [ f"--problem=diracs --n={ N1D } --device=default --reps=2",
                                       f"--problem=images --n={ N1D } --device=default --reps=2",
                                       f"--problem=images --method=pot --backend=auto --n=10000 --m={ MPOT } --device=default --reps=2" ], "default" ),

    # the grid page ( `bench_grid.py` ): N x N diracs against an image of 512 x 512 affine pixels, the dedicated solver and the
    # same diracs as a cloud, over N, all the cores
    "grid":        ( "cpu", "grid", [ "--side=64,128,256,512,1024,2048,4096 --solver=dedicated,generic --threads=-1",
                                      "--side=1024 --solver=dedicated,generic --threads=1,2,4,8,16,32,64,96" ], "default" ),   # ( over the threads )
    "gpu_grid":    ( "gpu", "grid", [ "--side=64,128,256,512,1024,2048 --solver=dedicated,generic --device=default" ], "default" ),

    # one diagram of diracs on a grid ( `bench_grid_diagram.py`: the dedicated geometry; the same seeds as a cloud for sdot, CGAL,
    # geogram ): one thread, and all the cores where a library has threads. The former certificate ( `cert` ) up to 1024 x 1024
    "grid_dedicated": ( "cpu", "grid_diagram", [ f"{ GRID_CASES } { GRID_NS } --method=zones --threads={{T}}",
                                                 f"{ GRID_CASES } --n=1048576 --method=zones --threads={ GRID_TS }",
                                                 f"{ GRID_CASES } --n=65536,262144,1048576 --method=cert --threads=1" ], "default" ),
    "grid_sdot":      ( "cpu", "diagram", [ f"{ GRID_CASES } { GRID_NS } --threads={{T}}", f"{ GRID_CASES } --n=1048576 --threads={ GRID_TS }" ], "default" ),
    "grid_cgal":      ( "cpu", "cgal",    [ f"{ GRID_CASES } { GRID_NS } --output=measures --threads=1" ], "default" ),
    "grid_geogram":   ( "cpu", "geogram", [ f"{ GRID_CASES } { GRID_NS } --threads={{T}}", f"{ GRID_CASES } --n=1048576 --threads={ GRID_TS }" ], "default" ),
    "gpu_grid_diagram": ( "gpu", "diagram", [ f"{ GRID_CASES } { GRID_NS } --kernel=float,double" ], "default" ),
    "gpu_grid_dedicated": ( "gpu", "grid_diagram", [ f"{ GRID_CASES } { GRID_NS } --method=zones,cert --device=default" ], "default" ),
}

# `--quick`: the flags each bench gets instead of its own
QUICK = {
    "diagram":  "--n=20000 --reps=1",
    "cgal":     "--n=20000 --reps=1",
    "geogram":  "--n=20000 --reps=1",
    "sequence": "--n=20000 --reps=1",
    "newton":   "--n=3000 --reps=1 --image-size=64",
    "one_d":    "--reps=1",
    "grid":     "--side=64,128 --reps=1",
    "grid_diagram": "--n=16384 --reps=1",
}

# result keys worth keeping ( the others are diagnostics of the benches )
KEEP = { "n", "dim", "threads", "kernel", "output", "status", "converged", "iterations", "diagrams", "ns_per_seed",
         "ns_per_seed_kernel", "ns_per_seed_wall", "t_total", "t_total_wall", "t_jit_wall", "t_eager_wall", "t_diag", "t_lin",
         "t_tree", "t_prepare", "t_first", "t_next", "ns_per_seed_next", "ns_per_seed_mean", "sequence", "acc_median",
         "acc_max", "nb_continuation_steps", "residual_rel", "step", "linear_solver", "program", "cgal_commit", "t_bsp_build",
         "geogram", "t_triangulation", "t_rvd", "t_linear", "max_diff_sdot", "residual_sdot", "grid", "residual", "level", "triangulations",
         "mean_neighbours", "simplices", "clock_ghz", "sm_clock_ghz", "t_ctor", "ns_per_seed_scratch", "t_scratch", "ns_per_seed_scratch_kernel",
         "t_total_cpp", "t_jit_kernels", "t_eager_kernels", "batch", "pixels", "method", "backend", "problem", "m", "error", "t_kernels", "skipped",
         "side", "solver", "precision", "ns_per_dirac", "grid_solver", "path", "t_geometry", "ns_per_seed_geometry", "flagged",
         "exact_path", "rounds", "mass_error" }


def errand( *args ):
    """the errand of this run when page.py runs in one, else the one on the PATH"""
    exe = os.environ.get( "ERRAND" ) or shutil.which( "errand" )
    if not exe:
        sys.exit( "page.py: no `errand` on the PATH" )
    return [ exe, *args ]


def project():
    """what errand reads of the project the current directory is in: its root, its settings, its environments"""
    r = subprocess.run( errand( "envs", "--json" ), capture_output = True, text = True )
    if r.returncode:
        sys.exit( f"page.py: `errand envs --json` failed ( { r.stderr.strip() } )" )
    proj = json.loads( r.stdout )
    root = Path( proj[ "root" ] )
    if not proj.get( "envs" ) or HERE != root and root not in HERE.parents:
        sys.exit( f"page.py: run it from the errand project that declares the environments and holds { HERE } ( cd ~/Projects ); "
                  f"errand found { root } here" )
    return proj


def env_kinds( proj, name ):
    """the kinds of jobs the environment can run: `cpu` always ( `--device=cpu` ), `gpu` too when its driver runs on the card"""
    if name not in proj[ "envs" ]:
        sys.exit( f"page.py: no errand environment { name !r } ( { ', '.join( sorted( proj[ 'envs' ] ) ) } )" )
    tags = proj[ "envs" ][ name ].get( "tags" ) or { }
    return ( "cpu", "gpu" ) if tags.get( "cuda" ) and tags.get( "driver" ) in ( "jax", "torch", "cupy" ) else ( "cpu", )


def job_fits( proj, env, job ):
    """a `*_torch` job runs in an environment whose driver is torch only ( elsewhere `import torch` fails: no row for it )"""
    return not job.endswith( "_torch" ) or ( proj[ "envs" ][ env ].get( "tags" ) or { } ).get( "driver" ) == "torch"


def label( quick, stamp, job ):
    """the name of a job's runs in errand: which batch, which job ( what `collect` reads back )"""
    return f"{ 'sdot-page-quick' if quick else 'sdot-page' }:{ stamp }:{ job }"


def with_quick( run, bench, quick ):
    """the flags of a run, those of `QUICK[ bench ]` replacing its own under `--quick`"""
    flags = run.split()
    if quick:
        extra = QUICK.get( bench, "" ).split()
        keys = { f.split( "=" )[ 0 ] for f in extra }
        flags = [ f for f in flags if f.split( "=" )[ 0 ] not in keys ] + extra
    return flags


# flags read once per PROCESS ( the thread pool, the served kernels ): errand runs the combinations of a matrix one after the
# other in ONE process, so a comma in them is split here into separate calls
PROCESS_WIDE = ( "--threads", "--pin", "--kernels", "--target" )


def split_process_wide( flags ):
    """the calls a run becomes: one per value of each process-wide flag"""
    calls = [ [ ] ]
    for f in flags:
        k, eq, v = f.partition( "=" )
        if eq and k in PROCESS_WIDE and "," in v:
            calls = [ c + [ f"{ k }={ x }" ] for c in calls for x in v.split( "," ) ]
        else:
            calls = [ c + [ f ] for c in calls ]
    return calls


def run_jobs( root, proj, env, kinds, jobs, stamp, args ):
    rel = os.path.relpath( HERE, root )
    with_threads = lambda r: r.replace( "{T}", args.threads )
    common = [ "--env", env, "-x", *( [ "--time", args.time ] if args.time else [ ] ) ]
    failed = 0
    if not args.no_build and any( JOBS[ j ][ 0 ] in kinds and JOBS[ j ][ 1 ] in BASELINES for j in jobs ):
        cmd = errand( "run", *common, "-n", label( args.quick, stamp, "baselines" ), f"{ rel }/build_baselines.py" )
        print( f"\n== { env }: the programs of CGAL and geogram ( { ' '.join( cmd[ 1: ] ) } )", flush = True )
        if subprocess.call( cmd, cwd = root, stdin = subprocess.DEVNULL ):
            print( "   ( they could not be built: their jobs will fail )", flush = True )
    for job in jobs:
        jkind, bench, runs, _ = JOBS[ job ]
        if jkind not in kinds or not job_fits( proj, env, job ):
            continue
        on_cpu = [ "--kernels=compile", "--device=cpu" ] if jkind == "cpu" and bench not in BASELINES else [ ]
        flags = lambda r: [ *with_quick( r, bench, args.quick ), *on_cpu ]
        for call in ( c for r in runs for c in split_process_wide( flags( with_threads( r ) ) ) ):
            # ( the target `bench_*.py::*` names the bench entries, and a comma in a value is a matrix only under `--grid=,` )
            cmd = errand( "run", "-o", *common, "--grid=,", "-n", label( args.quick, stamp, job ), f"{ rel }/{ FILES[ bench ] }::*", *call )
            print( f"\n== { env } { job }: { ' '.join( cmd[ 1: ] ) }", flush = True )
            code = subprocess.call( cmd, cwd = root, stdin = subprocess.DEVNULL )
            if code:
                failed += 1
                print( f"   ( exit { code }: the failed runs are recorded as such )", flush = True )
    return failed


@functools.cache
def defaults( bench ):
    """{ entry: { parameter: default } } of a bench file, read from its `bench( "name", key = Param( default, ... ) )`: errand
    records only the parameters given, the page matches on the others too ( `kernel`, `output`, ... ), as they were recorded"""
    out = { }
    for node in ast.walk( ast.parse( ( HERE / FILES[ bench ] ).read_text() ) ):
        name = lambda f: getattr( f, "id", None ) or getattr( f, "attr", None )
        if isinstance( node, ast.Call ) and name( node.func ) in ( "bench", "experiment" ) and node.args and isinstance( node.args[ 0 ], ast.Constant ):
            params = out.setdefault( node.args[ 0 ].value, { } )
            for kw in node.keywords:
                v = kw.value
                if kw.arg and isinstance( v, ast.Call ) and name( v.func ) == "Param":
                    given = v.args[ 0 ] if v.args else next( ( k.value for k in v.keywords if k.arg == "default" ), None )
                    try:
                        params[ kw.arg ] = ast.literal_eval( given )
                    except ( ValueError, TypeError, SyntaxError ):
                        pass                                 # ( a default computed: left out, as when it was not recorded )
    return out


def records( root, proj, env ):
    """the records of the page's runs in the environment: ( stamp, job, quick, result.json ), the runs of every bench entry"""
    # the runs are in errand's store since its ADR 0050 ( `errand runs path` ); before, in the project's outputs directory: both read
    bases = [ root / ( proj[ "settings" ].get( "outputs_directory" ) or "errand-outputs" ) / "runs" ]
    store = subprocess.run( errand( "runs", "path" ), cwd = root, capture_output = True, text = True )
    if store.returncode == 0 and store.stdout.strip():
        bases.insert( 0, Path( store.stdout.strip() ) )
    # ( `bench_x.py::*` records a run per call under `bench_x.py/`, its entries inside; `bench_x.py::name`, under `bench_x.py/name/` )
    summaries = [ s for b in bases for s in ( *( b / HERE.relative_to( root ) ).glob( "bench_*.py/summary.json" ),
                                              *( b / HERE.relative_to( root ) ).glob( "bench_*.py/*/summary.json" ) ) ]
    for summary in sorted( summaries ):
        for run in json.loads( summary.read_text() ).get( "entries" ) or { }:
            if f"-{ env }@" not in run:                     # ( the place is in the name: `<when>-<env>@<host>[-<params>]` )
                continue
            res = summary.parent / run / "result.json"
            try:
                rec = json.loads( res.read_text() )
            except ( OSError, ValueError ):
                continue
            what, _, rest = ( rec.get( "label" ) or "" ).partition( ":" )
            stamp, _, job = rest.partition( ":" )
            if rec.get( "env" ) == env and what in ( "sdot-page", "sdot-page-quick" ) and job in JOBS:   # ( not the jobs gone )
                yield stamp, job, what == "sdot-page-quick", rec


def collect( root, proj, envs, name, quick ):
    path = DOCS / f"{ name }{ '-quick' if quick else '' }.json"
    data = json.loads( path.read_text() ) if path.exists() else { "name": name, "rows": [ ], "envs": { } }
    for env in envs:
        recs = [ ( s, j, rec ) for s, j, q, rec in records( root, proj, env ) if q == quick ]
        if not recs:
            print( f"page.py: nothing recorded for { env }{ ' ( --quick )' if quick else '' }" )
            continue
        # each job from the LAST batch that ran it: `--only` reruns some jobs without losing the others
        latest = { }
        for s, j, _ in recs:
            latest[ j ] = max( s, latest.get( j, s ) )
        # the jobs no record speaks of keep the rows the file already has ( the file is the record of the batches whose
        # runs are gone: errand's store is a cache, and its records may be cleaned away )
        old = data[ "envs" ].get( env, { } )
        kept = [ x for x in data[ "rows" ] if x[ "env" ] == env and x[ "job" ] not in latest and x[ "job" ] in JOBS ]
        kept_stamps = { j: s for j, s in ( old.get( "stamps" ) or { } ).items() if j not in latest and j in JOBS }
        for x in kept:
            kept_stamps.setdefault( x[ "job" ], old.get( "stamp" ) or "" )
        latest.update( kept_stamps )
        stamp = max( latest.values() )
        rows = list( kept )
        hw_old = old.get( "kinds" )
        data[ "envs" ].pop( env, None )
        if hw_old:
            data[ "envs" ][ env ] = { "kinds": hw_old }
        for s, job, rec in sorted( recs, key = lambda x: ( x[ 1 ], x[ 2 ].get( "started" ) or 0 ) ):
            if s != latest[ job ] or rec.get( "again" ) or not job_fits( proj, env, job ):   # ( an older batch; a run stopped to be run again, its rerun counts )
                continue
            kind, bench = JOBS[ job ][ :2 ]
            # a record holds the entries its call ran ( `::*` ), each with its results; a record of one entry, its own
            entries = rec.get( "entries" ) or [ dict( name = ( rec.get( "name" ) or "" ).rsplit( "/", 1 )[ -1 ], status = rec.get( "status" ),
                                                      results = rec.get( "results" ) or { } ) ]
            given = defaults( bench )
            for e in entries:
                r = e.get( "results" ) or { }
                hw = { k[ 3: ]: v for k, v in r.items() if k.startswith( "hw_" ) and not ( bench in BASELINES and k == "hw_kernels" ) }
                if hw:                                       # ( the kernels of a baseline's run say nothing: it runs no loom kernel )
                    data[ "envs" ].setdefault( env, { } ).setdefault( "kinds", { } ).setdefault( kind, { } ).setdefault( "hw", { } ).update( hw )
                rows.append( dict( env = env, job = job, kind = kind, bench = e.get( "name" ), status = e.get( "status" ),
                                   params = { **given.get( e.get( "name" ), { } ), **( rec.get( "params" ) or { } ) },
                                   results = { k: v for k, v in r.items() if k in KEEP } ) )
        data[ "envs" ].setdefault( env, { } ).update( stamp = stamp, stamps = latest,
                                                      date = stamp.split( "_" )[ 0 ], commit = git_commit() )
        data[ "rows" ] = [ x for x in data[ "rows" ] if x[ "env" ] != env ] + rows
        print( f"page.py: { len( rows ) } runs of { env } ( { stamp } )" )
    data[ "updated" ] = datetime.date.today().isoformat()
    path.parent.mkdir( parents = True, exist_ok = True )
    path.write_text( json.dumps( data, indent = 1 ) + "\n" )
    print( f"page.py: wrote { path }" )


def git_commit():
    r = subprocess.run( [ "git", "-C", str( HERE ), "describe", "--always", "--dirty" ], capture_output = True, text = True )
    return r.stdout.strip() or None


def main():
    ap = argparse.ArgumentParser( description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter )
    ap.add_argument( "envs", nargs = "+", help = "errand environments ( each kind of job runs in the first one that can run it )" )
    ap.add_argument( "--name", default = None, help = "the machine's name on the page ( default: the prefix of the first environment )" )
    ap.add_argument( "--kind", choices = [ "cpu", "gpu" ], default = None, help = "run the jobs of this kind only" )
    ap.add_argument( "--only", default = "", help = f"comma-separated jobs ( { ', '.join( JOBS ) } )" )
    ap.add_argument( "--full", action = "store_true", help = "also the long jobs ( " + ", ".join( j for j, v in JOBS.items() if v[ 3 ] == "full" ) + " )" )
    ap.add_argument( "--quick", action = "store_true", help = "small sizes, one repetition: a smoke run ( written to <name>-quick.json )" )
    ap.add_argument( "--threads", default = "1,-1", help = "the thread counts of the CPU sweeps ( -1: the physical cores ), e.g. 1,8,-1" )
    ap.add_argument( "--no-build", action = "store_true", help = "do not build CGAL's and geogram's programs first ( build_baselines.py )" )
    ap.add_argument( "--time", default = None, help = "how long each job may take, for a batch system ( errand run --time, e.g. 0:20:00: short runs share one allocation of the environment; none: the time the environment declares )" )
    ap.add_argument( "--collect", action = "store_true", help = "do not run: rewrite the results file from the last recorded runs" )
    args = ap.parse_args()

    proj = project()
    root = Path( proj[ "root" ] )
    name = args.name or args.envs[ 0 ].split( "-" )[ 0 ]
    jobs = [ j for j in ( args.only.split( "," ) if args.only else JOBS ) if j ]
    if bad := [ j for j in jobs if j not in JOBS ]:
        sys.exit( f"page.py: unknown jobs { bad } ( { ', '.join( JOBS ) } )" )
    if not args.only:
        jobs = [ j for j in jobs if JOBS[ j ][ 3 ] == "default" or args.full ]

    failed = 0
    if not args.collect:
        stamp = datetime.datetime.now().strftime( "%Y-%m-%d_%Hh%Mm%S" )
        todo = [ args.kind ] if args.kind else [ "cpu", "gpu" ]
        for env in args.envs:
            kinds = [ k for k in env_kinds( proj, env ) if k in todo ]
            todo = [ k for k in todo if k not in kinds ]
            if kinds:
                failed += run_jobs( root, proj, env, kinds, jobs, stamp, args )
            else:
                print( f"page.py: nothing left for { env } ( its kinds run in an environment listed before )", flush = True )
    collect( root, proj, args.envs, name, args.quick )
    if failed:
        sys.exit( f"page.py: { failed } errand calls failed ( their rows say which runs )" )


if __name__ == "__main__":
    main()
