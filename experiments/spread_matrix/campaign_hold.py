"""Hugo, 2026-12-18: the step that keeps the cells ( `keep`, as sdot ) and the cells that empty held harder ( `grow`, `decay`, `ring` ).

ONE errand run that runs `library.py` for each setting ( `campaign_hold.py [capped|ramps|max]` ), two at a time on 8 cores each ( 22 errand runs launched at once broke their
pushes to lmo ). The rows of every solve in `rows.json`."""
import json, os, queue, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HOLD = [ "keep=0", "grow=4", "grow=4 ring=1", "grow=16 decay=0.7 ring=1" ]
JOBS = [ ( "bumps 1000 0:2", HOLD + [ "keep=0.5", "keep=0.02" ] ),        # ( `keep=0.1`: 300 matrices, 826 s, at 1000 already )
         ( "bumps 10000 0:2", HOLD ), ( "bumps 30000 0:1", HOLD ), ( "mixed 10000 0:1", HOLD ), ( "filaments 30000 0:1", HOLD ) ]
# ( second round: the strength grew without bound -- 4, 16, 64 ... -- and the linear solver failed; capped, and without the raised cells )
CAPPED = [ "grow=2 bmax=2 braised=0", "grow=4 bmax=4 braised=0", "grow=4 bmax=4", "grow=2 bmax=2" ]
JOBS_CAPPED = [ ( "bumps 10000 0:2", CAPPED ), ( "bumps 30000 0:1", CAPPED ), ( "mixed 10000 0:1", CAPPED[ :2 ] ), ( "filaments 30000 0:1", CAPPED[ :2 ] ) ]
# ( third round, Hugo 2026-12-18: the ramps of sdot on the target, and the step judged on the target plus a floor -- high, the area )
RAMPS = [ "ramp=0.5", "ramp=0.25" ]
FLOORED = [ "keep=0.1 kfloor=10", "keep=0.1 kfloor=100", "keep=0.01 kfloor=100" ]
JOBS_RAMPS = [ ( "bumps 1000 0:2", RAMPS + FLOORED ), ( "bumps 10000 0:2", RAMPS ), ( "bumps 30000 0:1", RAMPS ), ( "filaments 30000 0:1", RAMPS ), ( "mixed 10000 0:1", RAMPS[ :1 ] ) ]
# ( fourth round, 2026-12-19: the matrix never under the exact density, `max( exact, blurred + floor )` )
JOBS_MAX = [ ( "bumps 10000 0:2", [ "max=1" ] ), ( "bumps 30000 0:1", [ "max=1" ] ), ( "filaments 30000 0:1", [ "max=1" ] ), ( "mixed 10000 0:1", [ "max=1" ] ),
             ( "pixels-clusters 10000 0:1", [ "max=1" ] ), ( "filaments 10000 0:1", [ "max=1" ] ) ]
ROUNDS = { "": JOBS, "capped": JOBS_CAPPED, "ramps": JOBS_RAMPS, "max": JOBS_MAX }
CORES = [ "0-7", "8-15" ]
FREE = queue.Queue()
for c in CORES: FREE.put( c )


def run( k, job, opt, out ):
    sub = out / f"{ k :02d}"
    sub.mkdir( exist_ok = True )
    cores = FREE.get()
    cmd = [ "taskset", "-c", cores, sys.executable, str( Path( __file__ ).with_name( "library.py" ) ), *job.split(), "walls", "300", opt ]
    p = subprocess.run( cmd, env = { **os.environ, "ERRAND_OUT_DIR": str( sub ) }, capture_output = True, text = True, cwd = sub )
    FREE.put( cores )
    print( "".join( l + "\n" for l in p.stdout.splitlines() if l.startswith( "ROW" ) ) or f"FAILED { job } { opt }\n{ p.stderr[ -2000: ] }", end = "", flush = True )
    rows = sub / "rows.json"
    return json.loads( rows.read_text() ) if rows.exists() else [ ]


if __name__ == "__main__":
    out = Path( os.environ.get( "ERRAND_OUT_DIR" ) or sys.exit( "run with errand run -o" ) )
    todo = [ ( job, opt ) for job, opts in ROUNDS[ ( sys.argv[ 1: ] or [ "" ] )[ 0 ] ] for opt in opts ]
    with ThreadPoolExecutor( len( CORES ) ) as pool:
        futures = [ pool.submit( run, k, job, opt, out ) for k, ( job, opt ) in enumerate( todo ) ]
        rows = [ dict( r, setting = opt ) for f, ( job, opt ) in zip( futures, todo ) for r in f.result() ]
    ( out / "rows.json" ).write_text( json.dumps( rows ) )
