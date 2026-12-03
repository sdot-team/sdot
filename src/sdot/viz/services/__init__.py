"""The services a store's page can ask for ( sdot ADR 0001 §3, errand ADR 0026 / 0041 ): HTTP servers that know their store
from `X-Errand-Root` ( relayed by errand ) or from `--root` ( started by hand ), and answer in the chunk format of `store.py`.

    sdot.ao     `python -m sdot.viz.services.ao`: the baked occlusion of a frame ( `occlusion.py` )
    blender     `blender -b -P .../services/blender.py`: a picture of the current view by Cycles ( Blender's Python )
    sdot.region `python -m sdot.viz.services.region`: the cells of a region, rebuilt from the frame's sources

How each one runs is DATA, in `errand-services.json` beside this file ( sdot's own source of the descriptions: errand does
not read it ): the words of its command ( `{python}`, `{file:…}`, `{tool:blender}`, `{port}`, resolved by errand on the
machine that runs it ), its needs, the tools it uses ( Blender: where to look, where to read its version, the pinned
downloads ), and what its code is: `files: "sdot"`, files of sdot's repository, nothing installed ( Blender's script );
`python: "sdot"`, an env where sdot is installed, with the packages of `with` ( loom ) when they come from a checkout.

`declare( store )` writes the store's `services.json` ( format 4 ):

- `repos`: the REPOSITORIES the services' code comes from: sdot's, and loom's when loom is imported from a checkout ( a loom
  of the index comes with sdot's own requirements ). Each with its URL, the commit of its checkout, whether that commit is
  on the remote ( `pushed` ), where its project is in it ( `package` ), the files whose changes make another server
  ( `version_of` ), and `default`: `dev` when its checkout differs from that commit or the commit is not pushed, else
  `release`;
- `services`: each description as errand ADR 0041 takes it, but for its repositories, named `{ "repo": NAME, … }`.

The page chooses, per service ( each has its own env ) and per repository it uses, its commit ( `rev` ) or the checkout
you work on ( `dev: true` with `version_of`; errand runs the checkout declared by `errand serve dev REPO PATH` ), and
composes the descriptions it sends ( `compose` here says the same ). Outside a checkout, the Python services install `sdot==V` from the index, and
Blender, whose script is a file of the repository, is not offered. No path, no Python of the writer's.
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

HERE = Path( __file__ ).resolve().parent
VIZ = HERE.parent                                      # ( `version_of` in `errand-services.json`: relative to it )
DESCRIBED = HERE / "errand-services.json"
SOURCES = ( ".py", ".h", ".hpp", ".cpp", ".cxx", ".cu" )   # ( what makes another server, in a package's directory )


def described( ) -> dict:
    """this package's `errand-services.json`"""
    return json.loads( DESCRIBED.read_text() )


def _package_version( ) -> str | None:
    try:
        from importlib.metadata import version as dist_version
        return dist_version( "sdot" )
    except Exception:
        return None


def _git( where, *args ) -> str | None:
    try:
        got = subprocess.run( [ "git", "-C", str( where ), *args ], capture_output = True, text = True, timeout = 10 )
    except ( OSError, subprocess.TimeoutExpired ):
        return None
    return got.stdout.strip() if got.returncode == 0 else None


def _https( url: str ) -> str:
    """`git@github.com:owner/repo.git` -> `https://github.com/owner/repo`"""
    import re
    m = re.fullmatch( r"(?:ssh://)?git@([^:/]+)[:/](.+?)(?:\.git)?/?", url )
    if m:
        return f"https://{m.group( 1 )}/{m.group( 2 )}"
    return re.sub( r"\.git/?$", "", url )


def repository( module_dir ) -> dict | None:
    """the checkout a package's directory is in: its repository ( `git` ), its commit ( `rev` ), whether that commit is on
    the remote ( `pushed` ), where the package's project is in it ( `package`, "" for its top ), where the package's own
    directory is ( `path` ), and whether its files differ from the commit ( `modified` ); None outside a checkout"""
    module_dir = Path( module_dir ).resolve()
    rev = _git( module_dir, "rev-parse", "HEAD" )
    url = _git( module_dir, "remote", "get-url", "origin" )
    top = _git( module_dir, "rev-parse", "--show-toplevel" )
    if not rev or not url or not top:
        return None
    top = Path( top ).resolve()
    up = next( ( p for p in ( module_dir, *module_dir.parents ) if ( p / "pyproject.toml" ).is_file() ), None )
    pkg = up.relative_to( top ).as_posix() if up is not None and top in ( up, *up.parents ) else ""
    return { "git": _https( url ), "rev": rev, "pushed": bool( _git( module_dir, "branch", "-r", "--contains", rev ) ),
             "package": "" if pkg == "." else pkg, "path": module_dir.relative_to( top ).as_posix(),
             "modified": bool( _git( module_dir, "status", "--porcelain", "--untracked-files=no", "--", "." ) ) }


def _module_dir( name: str ):
    import importlib.util
    try:
        spec = importlib.util.find_spec( name )
    except ( ImportError, ValueError ):
        return None
    return Path( spec.origin ).parent if spec and spec.origin else None


def repositories( with_ = ( "loom", ) ) -> dict:
    """`repos` of services.json: sdot's checkout, and those of the packages of `with_` imported from a checkout; each with
    `path`, its package's directory in it ( not written: the services' `version_of` are made from it )"""
    out = { }
    for name, where in ( ( "sdot", VIZ.parent ), *( ( m, _module_dir( m ) ) for m in with_ ) ):
        r = repository( where ) if where is not None else None
        if r is None:
            continue
        out[ name ] = { "git": r[ "git" ], "rev": r[ "rev" ], "pushed": r[ "pushed" ], "package": r[ "package" ],
                        "version_of": [ f"{ r[ 'path' ] }/**/*{ e }" for e in SOURCES ],
                        "default": "dev" if r[ "modified" ] or not r[ "pushed" ] else "release", "path": r[ "path" ] }
    return out


def description( name: str, entry: dict, repos: dict, pkg: dict, with_ = ( "loom", ) ) -> dict | None:
    """service `name` as its page composes it: the description of errand ADR 0041, its repositories named
    `{ "repo": NAME, … }` ( `version_of` relative to the repository ); None when it cannot be said from here"""
    entry = dict( entry )
    files = entry.pop( "version_of", [ ] )
    of_files, of_python = entry.pop( "files", None ), entry.pop( "python", None )
    d = { "name": name, **entry }
    viz = f"{ repos[ 'sdot' ][ 'path' ] }/viz" if "sdot" in repos else None     # ( the viewer's directory in sdot's repository )
    if of_files:
        if of_files not in repos:
            return None                                 # ( a file of the repository, and no repository to name )
        d[ "files" ] = { "repo": of_files, "dir": viz, "version_of": [ f"{ viz }/{ f }" for f in files ] }
    if of_python:
        if of_python in repos:
            install = [ { "repo": m } for m in ( of_python, *with_ ) if m in repos ]   # ( installed: all of their packages' sources count )
            d[ "python" ] = { "install": install }
        else:
            v = _package_version()
            if not v:
                return None
            d[ "python" ] = { "install": [ f"{ pkg[ 'pip' ] }=={ v }" ], **( { "index": pkg[ "index" ] } if pkg.get( "index" ) else { } ) }
    return d


def compose( d: dict, repos: dict, chosen: dict | None = None ) -> dict:
    """what the page sends: `d` with its repositories said, each at its commit or from the checkout ( `chosen`: NAME ->
    "release" | "dev", else each one's default ) -- as the page's `svcCompose` does"""
    chosen = chosen or { }

    def said( ref: dict, files: bool ) -> dict:
        r = repos[ ref[ "repo" ] ]
        dev = chosen.get( ref[ "repo" ], r[ "default" ] ) == "dev"
        out = { "git": r[ "git" ], **( { "dev": True } if dev else { "rev": r[ "rev" ] } ) }
        if files and ref.get( "dir" ):
            out[ "dir" ] = ref[ "dir" ]
        if not files and r.get( "package" ):
            out[ "package" ] = r[ "package" ]
        if dev:
            out[ "version_of" ] = ref.get( "version_of" ) or r[ "version_of" ]
        return out

    out = dict( d )
    if isinstance( d.get( "files" ), dict ) and "repo" in d[ "files" ]:
        out[ "files" ] = said( d[ "files" ], True )
    if d.get( "python" ):
        out[ "python" ] = { **d[ "python" ], "install": [ said( x, False ) if isinstance( x, dict ) else x for x in d[ "python" ][ "install" ] ] }
    return out


def declare( store, dims: int | None = None ):
    """`services.json` in `store`: the repositories of the services' code, and the services that make sense for it ( all
    three are about 3D scenes ), their repositories named; `base`, the commit of sdot's checkout ( a picture from the
    checkout is marked with it )"""
    d = described()
    with_ = tuple( d.get( "with", [ ] ) )
    repos = repositories( with_ )
    services = { }
    if dims in ( None, 3 ):
        for name, entry in d[ "services" ].items():
            got = description( name, entry, repos, d.get( "package", { } ), with_ )
            if got is not None:
                services[ name ] = got
    used = { x[ "repo" ] for s in services.values() for x in [ s.get( "files" ), *( s.get( "python" ) or { } ).get( "install", [ ] ) ]
             if isinstance( x, dict ) and "repo" in x }
    repos = { k: { kk: vv for kk, vv in v.items() if kk != "path" } for k, v in repos.items() if k in used }
    path = Path( store ) / "services.json"
    tmp = path.with_name( f".services.json.{ os.getpid() }.tmp" )
    head = { "format": 4, **( { "base": repos[ "sdot" ][ "rev" ] } if "sdot" in repos else { } ) }
    tmp.write_text( json.dumps( { **head, "repos": repos, "services": services }, indent = 1 ) + "\n" )
    os.replace( tmp, path )
