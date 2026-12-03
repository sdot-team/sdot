"""The descriptions a store's page sends to errand ( errand ADR 0041 ): portable, in full, and what errand accepts."""
from errand import test

import re

# what errand's `ParsePageDesc` / `PageDesc.Check` accept ( errand: internal/svc/pagedesc.go )
KEYS = { "name", "protocol", "text", "run", "vars", "files", "python", "tools", "needs", "busy", "ready", "idle", "grace" }
REPO = { "git", "rev", "dev", "dir", "package", "version_of" }
NEEDS = { "gpus", "gpu_ram", "ram", "cpus" }
WORD = re.compile( r"\{[^{}]*\}" )
PIP = re.compile( r"[A-Za-z0-9][A-Za-z0-9._-]*(\[[A-Za-z0-9,._-]+\])?\s*([<>=!~]=?\s*[A-Za-z0-9.*+!_-]+(\s*,\s*[<>=!~]=?\s*[A-Za-z0-9.*+!_-]+)*)?" )


def _relative( p ):
    return p and not p.startswith( "/" ) and "\\" not in p and ".." not in p.split( "/" )


def _repo( r: dict, files: bool ):
    assert set( r ) <= REPO, set( r ) - REPO
    assert r.get( "git" ) and bool( r.get( "rev" ) ) != bool( r.get( "dev" ) ), r
    if r.get( "rev" ):
        assert re.fullmatch( r"[0-9a-f]{7,40}", r[ "rev" ] )
    assert "version_of" not in r or r.get( "dev" ), "version_of: a checkout's"
    assert all( _relative( f ) for f in r.get( "version_of", [ ] ) )
    if files:
        assert "package" not in r and ( "dir" not in r or _relative( r[ "dir" ] ) )
    else:
        assert "dir" not in r and ( not r.get( "package" ) or _relative( r[ "package" ] ) )


def _accepted( d: dict ):
    """the rules of errand's check, said again: a description sdot sends must pass them"""
    assert set( d ) <= KEYS, set( d ) - KEYS
    assert re.fullmatch( r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,63}", d[ "name" ] ) and d[ "run" ]
    if "files" in d:
        _repo( d[ "files" ], True )
    if "python" in d:
        assert set( d[ "python" ] ) <= { "install", "index" } and d[ "python" ][ "install" ]
        for x in d[ "python" ][ "install" ]:
            if isinstance( x, dict ):
                _repo( x, False )
            else:
                assert PIP.fullmatch( x ), x
    for w in d[ "run" ]:
        for f in WORD.findall( w ):
            what = f[ 1:-1 ]
            assert what in ( "python", "port" ) or re.fullmatch( r"(file|tool|port):[^{}]+", what ), f
            if what == "python":
                assert "python" in d
            if what.startswith( "file:" ):
                assert "files" in d and _relative( what[ 5: ] )
            if what.startswith( "tool:" ):
                assert what[ 5: ] in d.get( "tools", { } )
    assert set( d.get( "needs", { } ) ) <= NEEDS
    for k, v in d.get( "needs", { } ).items():                # ( a count, or a range of counts: "0-1", decided per machine )
        assert isinstance( v, int ) or re.fullmatch( r"\d+(-\d+)?", str( v ) ), ( k, v )


REPOS = { "sdot": { "git": "https://github.com/sdot-team/sdot", "rev": "807e1844da0bcc14a9f0a962cbe463c2e80e9950", "pushed": True, "package": "",
                    "version_of": [ "src/sdot/**/*.py" ], "default": "release", "path": "src/sdot" },
          "loom": { "git": "https://github.com/hleclerc/loom", "rev": "c582a2057b5c19505d193b160f4cd098548605cf", "pushed": True, "package": "",
                    "version_of": [ "src/loom/**/*.py" ], "default": "dev", "path": "src/loom" } }


if test( "each description, each repository at its commit or from the checkout, is one errand accepts, its files under the viewer's directory" ):
    from sdot.viz import services as S
    pkg = S.described()[ "package" ]
    for sdot in ( "release", "dev" ):
        for loom in ( "release", "dev" ):
            for name, entry in S.described()[ "services" ].items():
                d = S.compose( S.description( name, entry, REPOS, pkg ), REPOS, { "sdot": sdot, "loom": loom } )
                _accepted( d )
                assert d[ "name" ] == name
                if "files" in d:                              # ( Blender: sdot's files, the viewer's directory )
                    assert d[ "files" ][ "dir" ] == "src/sdot/viz" and d[ "files" ][ "git" ] == REPOS[ "sdot" ][ "git" ]
                    assert d[ "files" ].get( "dev", False ) == ( sdot == "dev" )
                    for w in d[ "run" ]:
                        for f in re.findall( r"\{file:([^{}]+)\}", w ):
                            assert ( S.VIZ / f ).is_file(), f
                    for f in d[ "files" ].get( "version_of", [ ] ):
                        assert ( S.VIZ.parents[ 2 ] / f ).is_file(), f
                if "python" in d:                             # ( sdot, then loom: one pip install, loom's checkout over the index's )
                    got = d[ "python" ][ "install" ]
                    assert [ x[ "git" ] for x in got ] == [ REPOS[ "sdot" ][ "git" ], REPOS[ "loom" ][ "git" ] ]
                    assert [ x.get( "dev", False ) for x in got ] == [ sdot == "dev", loom == "dev" ]


if test( "without loom's checkout, the env installs sdot alone ( its requirements bring loom from the index )" ):
    from sdot.viz import services as S
    repos = { "sdot": REPOS[ "sdot" ] }
    d = S.compose( S.description( "sdot.ao", S.described()[ "services" ][ "sdot.ao" ], repos, S.described()[ "package" ] ), repos )
    _accepted( d )
    assert [ x[ "git" ] for x in d[ "python" ][ "install" ] ] == [ REPOS[ "sdot" ][ "git" ] ]


if test( "Blender takes a card where the machine has one, none elsewhere ( the Mac ): gpus 0-1" ):
    from sdot.viz import services as S
    assert S.described()[ "services" ][ "blender" ][ "needs" ][ "gpus" ] == "0-1"


if test( "outside a checkout, the Python services come from the index, and Blender, a file of the repository, is not offered" ):
    from sdot.viz import services as S
    pkg = S.described()[ "package" ]
    ds = { n: S.description( n, e, { }, pkg ) for n, e in S.described()[ "services" ].items() }
    assert ds[ "blender" ] is None
    if S._package_version():
        for n in ( "sdot.ao", "sdot.region" ):
            _accepted( ds[ n ] )
            assert ds[ n ][ "python" ][ "install" ][ 0 ].startswith( "sdot==" )


if test( "a store's services.json: format 4, the repositories, the descriptions they compose, no path of the writer's" ):
    import json
    import tempfile
    from pathlib import Path
    from sdot.viz.services import declare, compose
    d = tempfile.mkdtemp()
    declare( d )
    text = Path( d, "services.json" ).read_text()
    j = json.loads( text )
    assert j[ "format" ] == 4 and set( j[ "services" ] ) <= { "blender", "sdot.ao", "sdot.region" }
    for r in j[ "repos" ].values():
        assert r[ "default" ] in ( "release", "dev" ) and "path" not in r
    for n, desc in j[ "services" ].items():
        for chosen in ( { }, { k: "release" for k in j[ "repos" ] }, { k: "dev" for k in j[ "repos" ] } ):
            got = compose( desc, j[ "repos" ], chosen )
            _accepted( got )
            assert got[ "name" ] == n
    assert str( Path.home() ) not in text
    declare( d, dims = 2 )
    assert json.loads( Path( d, "services.json" ).read_text() )[ "services" ] == { }, "only about 3D scenes"
