"""PETSc's solvers on the systems of sdot's Newton solves, against sdot's own ( `linref.cpp`: the multigrid, Eigen's Cholesky ).

    errand run -o --env n14-petsc sdot-ffi/bench/linear/petsc/petsc_bench.py stage=scan systems=/workdir2/hugo.leclerc/petsc-systems

Stages: `scan` every configuration on the middle system of each case, at `procs=`; `scaling` the configurations of `configs=` over `procs=`;
`seq` the whole sequence of a Newton solve with a reused preconditioner. Results: one JSON line per run in `rows.jsonl`, and the table printed.
Every run is a process of its own ( a crash or a timeout loses one line ), on the SAME cores for the ranks and for sdot's threads:
`procs` cores spread evenly over the machine.
"""
import errand
import os, sys, json, signal, subprocess, glob, re, time

HERE = os.path.dirname( os.path.abspath( __file__ ) )
kv = dict( a.split( "=", 1 ) for a in sys.argv[ 1: ] )
SYS = kv[ "systems" ]
STAGE = kv.get( "stage", "scan" )
PROCS = [ int( p ) for p in kv.get( "procs", "8" ).split( "," ) ]
TOL = kv.get( "tol", "1e-6" )
TIMEOUT = int( kv.get( "timeout", 120 ) )
REPS = int( kv.get( "reps", 3 ) )
PLACE = kv.get( "place", "socket" )                   # spread | socket | compact, the cores of the ranks and of sdot's threads
DEVICE = kv.get( "device", "cpu" )
OUT = os.environ.get( "ERRAND_OUT_DIR", "." )
NCORES = int( kv.get( "cores", os.cpu_count() ) )

HYPRE3 = "-pc_type hypre -pc_hypre_boomeramg_coarsen_type HMIS -pc_hypre_boomeramg_interp_type ext+i -pc_hypre_boomeramg_P_max 4"
GAMG = "-pc_type gamg"
C = {   # name: ( gauge, options )
    "jacobi":            ( "null", "-pc_type jacobi" ),
    "sor":               ( "null", "-pc_type sor -pc_sor_local_symmetric" ),
    "icc0":              ( "null", "-pc_type bjacobi -sub_pc_type icc -sub_pc_factor_levels 0" ),
    "icc1":              ( "null", "-pc_type bjacobi -sub_pc_type icc -sub_pc_factor_levels 1" ),
    "asm-icc0":          ( "null", "-pc_type asm -pc_asm_overlap 2 -sub_pc_type icc" ),
    "gamg":              ( "null", GAMG ),
    "gamg-pin":          ( "pin",  GAMG ),
    "gamg-thr0":         ( "null", GAMG + " -pc_gamg_threshold 0.0" ),
    "gamg-thr.02":       ( "null", GAMG + " -pc_gamg_threshold 0.02" ),
    "gamg-thr.05":       ( "null", GAMG + " -pc_gamg_threshold 0.05" ),
    "gamg-agg0":         ( "null", GAMG + " -pc_gamg_aggressive_coarsening 0" ),
    "gamg-agg2":         ( "null", GAMG + " -pc_gamg_aggressive_coarsening 2" ),
    "gamg-nosmooth":     ( "null", GAMG + " -pc_gamg_agg_nsmooths 0 -ksp_type fcg -mg_levels_ksp_max_it 3" ),
    "gamg-cheb1":        ( "null", GAMG + " -mg_levels_ksp_max_it 1" ),
    "gamg-cheb3":        ( "null", GAMG + " -mg_levels_ksp_max_it 3" ),
    "gamg-cheb-sor":     ( "null", GAMG + " -mg_levels_pc_type sor" ),
    "gamg-rich-sor":     ( "null", GAMG + " -mg_levels_ksp_type richardson -mg_levels_pc_type sor -mg_levels_ksp_max_it 1" ),
    "gamg-full":         ( "null", GAMG + " -pc_mg_type full" ),
    "gamg-kcycle-like":  ( "null", GAMG + " -pc_mg_cycle_type w" ),
    "hypre":             ( "null", "-pc_type hypre" ),
    "hypre-pin":         ( "pin",  "-pc_type hypre" ),
    "hypre-hmis":        ( "null", HYPRE3 ),
    "hypre-hmis-agg1":   ( "null", HYPRE3 + " -pc_hypre_boomeramg_agg_nl 1" ),
    "hypre-hmis-agg1-.5":( "null", HYPRE3 + " -pc_hypre_boomeramg_agg_nl 1 -pc_hypre_boomeramg_strong_threshold 0.5" ),
    "hypre-hmis-cheb":   ( "null", HYPRE3 + " -pc_hypre_boomeramg_relax_type_all Chebyshev" ),
    "hypre-hmis-l1":     ( "null", HYPRE3 + " -pc_hypre_boomeramg_relax_type_all l1scaled-SOR/Jacobi" ),
    "hypre-pmis-l1":     ( "null", HYPRE3.replace( "HMIS", "PMIS" ) + " -pc_hypre_boomeramg_relax_type_all l1scaled-Jacobi" ),
    "cholesky":          ( "pin",  "-ksp_type preonly -pc_type cholesky -pc_factor_mat_ordering_type nd" ),
    "cholmod":           ( "pin",  "-ksp_type preonly -pc_type cholesky -pc_factor_mat_solver_type cholmod" ),
    "mumps":             ( "pin",  "-ksp_type preonly -pc_type cholesky -pc_factor_mat_solver_type mumps" ),
    "mumps-blr-pc":      ( "pin",  "-pc_type cholesky -pc_factor_mat_solver_type mumps -mat_mumps_icntl_35 1 -mat_mumps_cntl_7 1e-3" ),
    "superlu_dist":      ( "pin",  "-ksp_type preonly -pc_type lu -pc_factor_mat_solver_type superlu_dist" ),
}
ONE_RANK = { "cholesky", "cholmod" }                  # sequential in PETSc ( CHOLMOD's BLAS takes the threads )
REF = [ "sdot-mg", "sdot-amg", "sdot-chol" ]

def labels():
    out = {}
    for f in sorted( glob.glob( os.path.join( SYS, "*_*.bin" ) ) ):
        m = re.match( r"(.*)_(\d+)\.bin$", os.path.basename( f ) )
        out.setdefault( m[ 1 ], [] ).append( ( int( m[ 2 ] ), f ) )
    return { k: [ f for _, f in sorted( v ) ] for k, v in out.items() }

def dim_of( label ):
    return 3 if "3d" in label or "planes" in label else 2

ALLOWED = sorted( os.sched_getaffinity( 0 ) )        # in a slurm allocation, the cores it gives: never pin outside them

def package( c ):
    try: return int( open( f"/sys/devices/system/cpu/cpu{ c }/topology/physical_package_id" ).read() )
    except OSError: return 0

def cores( p ):
    if PLACE == "socket":                             # spread over ONE socket ( its L3 slices and memory channels ) if it has enough
        by = {}
        for c in ALLOWED: by.setdefault( package( c ), [] ).append( c )
        pool = max( by.values(), key = len )
        if len( pool ) < p: pool = ALLOWED
    else:
        pool = ALLOWED
    if PLACE == "compact": return pool[ :p ]
    return [ pool[ len( pool ) * k // p ] for k in range( p ) ]

def build_linref():
    exe = os.path.join( os.environ.get( "ERRAND_BUILD_DIR", OUT ), "linref" )
    root = os.path.join( HERE, "..", "..", "..", "..", )
    loom, sdot = os.path.join( root, "loom/src/loom" ), os.path.join( root, "sdot-ffi/src/sdot" )
    eigen = next( iter( glob.glob( os.path.expanduser( "~/.cache/loom/ext/eigen-*" ) ) + glob.glob( os.path.join( root, "errand-outputs/caches/loom/ext/eigen-*" ) ) + glob.glob( "/data/Projects-rsync/errand-outputs/caches/loom/ext/eigen-*" ) ), None )
    if eigen is None: return None
    cxx = os.environ.get( "CXX", "x86_64-conda-linux-gnu-g++" )
    os.makedirs( os.path.dirname( exe ), exist_ok = True )
    cmd = f"{ cxx } -std=c++20 -O3 -march=native -fvisibility=hidden -I{ loom }/include -I{ sdot }/include -I{ eigen } { HERE }/linref.cpp { loom }/cpp/runtime/cpu_thread_pool.cpp -o { exe } -pthread"
    r = subprocess.run( cmd, shell = True, capture_output = True, text = True )
    print( cmd ); print( r.stderr[ -3000: ], flush = True )
    return exe if r.returncode == 0 else None

def run( cmd, env = None, log = None ):
    t = time.time()
    P = subprocess.Popen( cmd, stdout = subprocess.PIPE, stderr = subprocess.PIPE, text = True, start_new_session = True,
                          env = { **os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", **( env or {} ) } )
    try:
        out, err = P.communicate( timeout = TIMEOUT )
    except subprocess.TimeoutExpired:
        os.killpg( P.pid, signal.SIGTERM )            # ( mpiexec takes its ranks down on SIGTERM )
        try: P.communicate( timeout = 10 )
        except subprocess.TimeoutExpired: os.killpg( P.pid, signal.SIGKILL ); P.communicate()
        return { "error": f"timeout { TIMEOUT } s" }
    r = subprocess.CompletedProcess( cmd, P.returncode, out, err )
    if log:                                           # ( `-log_view` in `opts=`: PETSc's profile, kept beside the rows )
        with open( os.path.join( OUT, log ), "w" ) as f: f.write( out )
    for l in r.stdout.splitlines():
        if l.startswith( "JSON " ):
            d = json.loads( l[ 5: ] )
            un = [ x.strip() for x in ( r.stdout + r.stderr ).splitlines() if not x.startswith( "JSON " ) and "no unused" not in x and ( "unused" in x.lower() or "left" in x.lower() and "option" in x.lower() ) ]
            if un: d[ "warn" ] = un[ :3 ]
            d[ "wall" ] = time.time() - t
            return d
    return { "error": ( r.stderr or r.stdout )[ -400: ] }

def petsc( name, files, p, mode ):
    gauge, opts = C[ name ]
    extra = kv.get( "opts", "" )
    if DEVICE == "cuda": opts += " -vec_type cuda -mat_type aijcusparse"
    cs = ",".join( map( str, cores( p ) ) )
    cmd = [ "mpiexec", "-n", str( p ), "-bind-to", f"user:{ cs }", sys.executable, os.path.join( HERE, "petsc_worker.py" ), f"mode={ mode }", "files=" + ",".join( files ),
            f"gauge={ gauge }", f"reps={ REPS }", f"tol={ TOL }", f"device={ DEVICE }", "mat=" + ( "aijcusparse" if DEVICE == "cuda" else "aij" ), f"opts={ opts } { extra } -options_left" ]
    if mode == "seq": cmd += [ f"rebuild={ kv.get( 'rebuild', 4 ) }", f"recycle={ kv.get( 'recycle', 2 ) }" ]
    env = { "OMP_NUM_THREADS": str( p ), "OPENBLAS_NUM_THREADS": str( p ) } if name in ONE_RANK and p > 1 else None
    if name in ONE_RANK and p > 1:
        cmd[ 2 ] = "1"; cmd[ 4 ] = "none"
        cmd = [ "taskset", "-c", cs ] + cmd
    log = f"log_view_{ name }_x{ p }_{ os.path.basename( files[ 0 ] ) }.txt" if "-log_view" in extra else None
    return run( cmd, env, log )

def sdot( name, files, p, mode, exe, dim ):
    """ `sdot-mg`, `sdot-amg` ( the classical coarsening ), `sdot-chol`; `:key=value` after the name sets a field of the multigrid
    ( `sdot-amg:nu=2:cheb=4` ) """
    base, *sets = name.split( ":" )
    cs = ",".join( map( str, cores( p ) ) )
    cmd = [ "taskset", "-c", cs, exe, mode, base[ 5: ], str( dim ), TOL, str( REPS ), *sets, *files ]
    return run( cmd, { "SDOT_NB_THREADS": str( p ), "SDOT_PIN_THREADS": "1", "SDOT_AFFINE_THREADS": kv.get( "affine", "1" ) } )

exe = build_linref()
print( "linref:", exe, flush = True )
if exe is None and any( n.startswith( "sdot" ) for n in kv.get( "configs", "sdot" ).split( "," ) ):
    sys.exit( "linref did not build: no sdot run possible" )
labs = labels()
want = kv[ "cases" ].split( "," ) if "cases" in kv else list( labs )
names = kv[ "configs" ].split( "," ) if "configs" in kv else REF + list( C )
rows = []
jsonl = open( os.path.join( OUT, "rows.jsonl" ), "a" )
jobs = [ ( l, n, p ) for l in want for p in PROCS for n in names ]
for j, ( lab, name, p ) in enumerate( jobs ):
    files = labs[ lab ]
    if STAGE != "seq": files = [ files[ len( files ) // 2 ] ]
    errand.step( f"{ lab } { name } x{ p }", done = j / len( jobs ) )
    load0 = os.getloadavg()[ 0 ]                      # ( the machine may be shared outside errand: a loaded one disturbs the timings )
    if name.startswith( "sdot" ):
        if exe is None or ( name == "sdot-chol" and ( dim_of( lab ) == 3 and "1000000" in lab ) ): continue
        d = sdot( name, files, p, "seq" if STAGE == "seq" else "single", exe, dim_of( lab ) )
    else:
        d = petsc( name, files, p, "seq" if STAGE == "seq" else "single" )
    if STAGE == "seq": d.pop( "mem_mb", None )        # ( the systems are loaded along the way: the peak says nothing of the solver )
    d.update( case = lab, config = name, procs = p, stage = STAGE, place = PLACE, load = round( load0, 1 ), cores = ",".join( map( str, cores( p ) ) ) )
    rows.append( d ); jsonl.write( json.dumps( d ) + "\n" ); jsonl.flush()
    if "error" in d: print( f"{ lab :22} x{ p :<3} { name :20} ERROR { d[ 'error' ][ -160: ] !r}", flush = True )
    else: print( f"{ lab :22} x{ p :<3} { name :20} total { d[ 't_total' ] :8.3f} s  setup { d[ 't_setup' ] :8.3f}  solve { d[ 't_solve' ] :8.3f}  its { d[ 'its' ] :5}  true_rel { d[ 'true_rel' ] :.1e}  mem { d.get( 'mem_mb', 0 ) :7.0f} MB { d.get( 'warn', '' ) } load { d[ 'load' ] } { d.get( 'levels', '' ) }", flush = True )
errand.result( runs = len( rows ), errors = sum( "error" in r for r in rows ) )
