"""A page written, and where it opens, a link a terminal opens with a ctrl+click.

The page is written beside its place then renamed over it: a reader never sees half of it, not even
errand bringing it back while the run writes it again. Where it opens is `errand.view`'s to say: in a run, errand does, on the
machine one looks from; by hand, errand's Python does, on the error output, once per page."""
import os
from pathlib import Path


def write_page( path, text: str ) -> Path:
    path = Path( path )
    path.parent.mkdir( parents = True, exist_ok = True )
    tmp = path.with_name( f".{ path.name }.{ os.getpid() }.tmp" )
    tmp.write_text( text )
    tmp.replace( path )
    announce( path )
    return path


def announce( path ):
    import errand
    errand.view( Path( path ).absolute() )
