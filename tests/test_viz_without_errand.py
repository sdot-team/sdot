"""What sdot's viewer says of where a page, a store open, launched by hand: errand's Python says it, once, on the error output."""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from errand import test

VIZ = Path( __file__ ).resolve().parents[ 1 ] / "src" / "sdot" / "viz"


def python( code, cwd, **env ):
    # `announce.py` alone: it needs neither loom nor the rest of sdot
    load = f"import importlib.util as u\ns = u.spec_from_file_location( 'announce', { str( VIZ / 'announce.py' )!r} )\na = u.module_from_spec( s )\ns.loader.exec_module( a )\n"
    # by hand: the errand-lib of the environment, not the one a run is handed
    e = { **{ k: v for k, v in os.environ.items() if k != "PYTHONPATH" and not k.startswith( "ERRAND" ) }, "PYTHONIOENCODING": "utf-8", **env }
    return subprocess.run( [ sys.executable, "-c", load + code ], cwd = cwd, env = e, stdout = subprocess.PIPE, stderr = subprocess.PIPE, text = True, encoding = "utf-8" )


if test( "by hand, where a page opens is said once, on the error output; in a run, errand says it" ):
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path( tmp ).resolve()
        r = python( "a.write_page( 'p.html', 'x' ); a.write_page( 'p.html', 'y' )\nprint( 'on' )", tmp )
        assert r.returncode == 0 and r.stdout == "on\n", r
        assert len( r.stderr.splitlines() ) == 1 and f"p.html  { ( tmp / 'p.html' ).as_uri() }" in r.stderr, r
        assert ( tmp / "p.html" ).read_text() == "y"
        r = python( "a.write_page( 'p.html', 'x' )\nprint( 'on' )", tmp, ERRAND_STEPS = str( tmp / "steps.jsonl" ) )
        assert r.returncode == 0 and r.stdout == "on\n" and not r.stderr and "p.html" in ( tmp / "steps.jsonl" ).read_text(), r
