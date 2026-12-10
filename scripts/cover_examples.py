"""Which kernels do the examples need that the wheel does not hold?

    errand run -o --env numpy scripts/cover_examples.py loom_wheel=../loom/dist/loom_ffi-X.whl sdot_wheel=dist/sdot-X-....whl \
        framework=jax which=docs,pysdot

The wheels are installed in a clean virtual environment, then each example runs there on its own, with an EMPTY kernel cache
and `LOOM_KERNELS=auto`: whatever the catalogue of the wheel holds is used, and every kernel it lacks is compiled into the
cache. So the files left in that cache are exactly the kernels the example needs and the wheel does not have, all at once
( `LOOM_KERNELS=catalogue` would stop at the first one ).

Writes `coverage.json` ( per example: status, seconds, the kernels compiled ) and a summary in the output directory.
`which`: `docs` ( docs/examples/*.py ), `pysdot` ( the examples of a pysdot checkout, through `sdot.pysdot.install()` ).
"""
import errand
import json, os, re, shutil, subprocess, sys, tempfile, time
from pathlib import Path

ROOT = Path( __file__ ).resolve().parents[ 1 ]

# the examples of the documentation that make sense alone: not the test of dask, nor the one that needs pyxel
DOCS_SKIP = { "__init__.py", "test_dask.py", "image_correlation_pyxel.py" }
DEPS = [ "numpy", "scipy", "matplotlib", "pillow", "icecream", "tabulate", "scikit-fmm", "numdifftools", "optax" ]

RUNNER = '''
import os, sys, runpy, json, atexit
path, kind, journal_out = sys.argv[ 1 ], sys.argv[ 2 ], sys.argv[ 3 ]
def _dump():
    from loom.compilation import journal
    json.dump( [ { "name": k[ "code_name" ], "outcome": k[ "outcome" ] } for k in journal._kernels ], open( journal_out, "w" ) )
atexit.register( _dump )
os.environ.setdefault( "MPLBACKEND", "Agg" )
if kind == "pysdot":
    import sdot.pysdot
    sdot.pysdot.install()
sys.path.insert( 0, os.path.dirname( path ) )
sys.argv = [ path ]
runpy.run_path( path, run_name = "__main__" )
'''


def kernels_in( cache: Path ):
    """names of the kernels compiled into `cache`: one per library, the hash and the build suffix dropped"""
    names = set()
    for f in cache.rglob( "*" ):
        if f.suffix in ( ".so", ".dylib", ".dll" ):
            names.add( f.stem )
    return sorted( names )


def main( loom_wheel, sdot_wheel, framework = "jax", which = "docs", pysdot = "~/Code/pysdot/examples", timeout = "400", only = "" ):
    out = Path( os.environ.get( "ERRAND_OUT_DIR" ) or sys.exit( "run with -o" ) )
    work = Path( tempfile.mkdtemp( prefix = "cover_" ) )
    venv = work / "venv"
    subprocess.run( [ sys.executable, "-m", "venv", str( venv ) ], check = True )
    py = venv / ( "Scripts" if os.name == "nt" else "bin" ) / "python"
    extra = [ "jax" ] if framework == "jax" else [ "torch" ] if framework == "torch" else []
    subprocess.run( [ str( py ), "-m", "pip", "install", "--quiet", str( Path( loom_wheel ).resolve() ), str( Path( sdot_wheel ).resolve() ),
                      *DEPS, *extra ], check = True )
    ( work / "runner.py" ).write_text( RUNNER )

    todo = []
    for w in which.split( "," ):
        if w == "docs":
            todo += [ ( "docs", p ) for p in sorted( ( ROOT / "docs" / "examples" ).glob( "*.py" ) ) if p.name not in DOCS_SKIP ]
        elif w == "pysdot":
            base = Path( pysdot ).expanduser()
            todo += [ ( "pysdot", p ) for p in sorted( base.rglob( "*.py" ) )
                      if p.name not in ( "__init__.py", "FluidSystem.py", "fast_marching.py" ) and "util" not in p.parts ]
    if only:
        todo = [ t for t in todo if re.search( only, str( t[ 1 ] ) ) ]

    report = {}
    for kind, path in todo:
        name = f"{ kind }/{ path.name if kind == 'docs' else path.relative_to( Path( pysdot ).expanduser() ) }"
        cache, scratch = work / "cache", work / "scratch"
        shutil.rmtree( cache, ignore_errors = True ); shutil.rmtree( scratch, ignore_errors = True )
        cache.mkdir(); scratch.mkdir()
        env = { **os.environ, "LOOM_CACHE_DIR": str( cache ), "LOOM_KERNELS": "auto", "LOOM_FRAMEWORK": framework, "MPLBACKEND": "Agg" }
        env.pop( "PYTHONPATH", None )
        t0 = time.time()
        try:
            r = subprocess.run( [ str( py ), str( work / "runner.py" ), str( path ), kind, str( work / "journal.json" ) ], cwd = scratch, env = env, timeout = float( timeout ),
                                capture_output = True, text = True )
            status, tail = ( "ok" if r.returncode == 0 else f"exit { r.returncode }" ), ( r.stderr or "" )[ -600: ]
        except subprocess.TimeoutExpired as e:
            status, tail = "timeout", ( ( e.stderr or b"" ).decode( errors = "replace" ) if isinstance( e.stderr, bytes ) else e.stderr or "" )[ -300: ]
        journal = json.loads( ( work / "journal.json" ).read_text() ) if ( work / "journal.json" ).is_file() else []
        ( work / "journal.json" ).unlink( missing_ok = True )
        missing = sorted( { k[ "name" ] for k in journal if k[ "outcome" ] == "compiled" } )
        report[ name ] = { "status": status, "seconds": round( time.time() - t0, 1 ), "from_catalogue": sum( k[ "outcome" ] == "catalogue" for k in journal ),
                           "compiled": sum( k[ "outcome" ] == "compiled" for k in journal ), "compiled_names": missing, "units_in_cache": len( kernels_in( cache ) ),
                           "stderr_tail": tail if status != "ok" else "" }
        r = report[ name ]
        print( f"{ name:55s} { status:10s} { r[ 'seconds' ]:7.1f} s   catalogue { r[ 'from_catalogue' ] }, compiled { r[ 'compiled' ] }  { ' '.join( missing ) }", flush = True )
        ( out / "coverage.json" ).write_text( json.dumps( report, indent = 1 ) )

    print( f"\ncompiled over { len( report ) } example(s): { sum( v[ 'compiled' ] for v in report.values() ) } kernel(s)" )
    shutil.rmtree( work, ignore_errors = True )


if p := errand.experiment( "cover", loom_wheel = errand.Param( "" ), sdot_wheel = errand.Param( "" ), framework = errand.Param( "jax" ),
                           which = errand.Param( "docs" ), only = errand.Param( "" ) ):
    main( p.loom_wheel, p.sdot_wheel, p.framework, p.which, only = p.only )
