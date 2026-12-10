"""Split a built sdot wheel in two, so that each stays under the 100 MB of PyPI: the wheel without the card kernels, and `sdot-cuda`, the
kernels of the cards alone ( `sdot/kernel-catalogue/cuda-*` ), installed over the same package directory ( `pip install sdot[cuda]` ).

    python scripts/split_wheel.py dist/sdot-X-py3-none-manylinux_2_28_x86_64.whl [--drop cpu-x86-64-v4] [--out DIR]

`--drop TAG`: a catalogue directory to leave out of both ( a level that is not shipped ). Lookup is by directory, so the two wheels need
nothing from each other at run time: with `sdot-cuda` absent, a card behaves as one the catalogue holds nothing for ( the kernels are compiled ).
"""
import argparse, base64, hashlib, re, zipfile
from pathlib import Path

CUDA = "sdot/kernel-catalogue/cuda-"


def digest( data: bytes ) -> str:
    return "sha256=" + base64.urlsafe_b64encode( hashlib.sha256( data ).digest() ).rstrip( b"=" ).decode()


def write_wheel( path: Path, files: dict ):
    """`files`: name -> bytes; RECORD is made here."""
    dist_info = next( n.split( "/" )[ 0 ] for n in files if n.endswith( ".dist-info/WHEEL" ) )
    files = { n: d for n, d in files.items() if n != f"{ dist_info }/RECORD" }
    record = "".join( f"{ n },{ digest( d ) },{ len( d ) }\n" for n, d in files.items() ) + f"{ dist_info }/RECORD,,\n"
    with zipfile.ZipFile( path, "w", zipfile.ZIP_DEFLATED, compresslevel = 9 ) as z:
        for n, d in files.items():
            z.writestr( zipfile.ZipInfo( n, ( 2026, 12, 10, 0, 0, 0 ) ), d, compress_type = zipfile.ZIP_DEFLATED )
        z.writestr( f"{ dist_info }/RECORD", record )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument( "wheel" )
    ap.add_argument( "--drop", action = "append", default = [] )
    ap.add_argument( "--out", default = None )
    a = ap.parse_args()
    src = Path( a.wheel )
    out = Path( a.out ) if a.out else src.parent
    out.mkdir( parents = True, exist_ok = True )
    with zipfile.ZipFile( src ) as z:
        files = { i.filename: z.read( i ) for i in z.infolist() }
    dropped = [ n for n in files if any( n.startswith( f"sdot/kernel-catalogue/{ t }/" ) for t in a.drop ) ]
    for n in dropped:
        del files[ n ]
    cuda = { n: d for n, d in files.items() if n.startswith( CUDA ) }
    main_files = { n: d for n, d in files.items() if n not in cuda }

    dist_info = next( n.split( "/" )[ 0 ] for n in files if n.endswith( ".dist-info/WHEEL" ) )
    name, version = re.match( r"(.+)-([^-]+)\.dist-info$", dist_info ).groups()
    meta = main_files[ f"{ dist_info }/METADATA" ].decode()
    head, sep, body = meta.partition( "\n\n" )
    extra = f"Provides-Extra: cuda\nRequires-Dist: { name }-cuda=={ version }; extra == \"cuda\""
    main_files[ f"{ dist_info }/METADATA" ] = ( head + "\n" + extra + sep + body ).encode()
    write_wheel( out / src.name, main_files )

    cuda_info = f"{ name }_cuda-{ version }.dist-info"
    wheel = main_files[ f"{ dist_info }/WHEEL" ].decode()
    cuda_files = dict( cuda )
    cuda_files[ f"{ cuda_info }/WHEEL" ] = wheel.encode()
    cuda_files[ f"{ cuda_info }/METADATA" ] = ( f"Metadata-Version: 2.1\nName: { name }-cuda\nVersion: { version }\n"
        f"Summary: Precompiled CUDA kernels of { name } ( install with `pip install { name }[cuda]` )\n"
        f"Requires-Dist: { name }=={ version }\n" ).encode()
    cuda_name = src.name.replace( f"{ name }-", f"{ name }_cuda-", 1 )
    write_wheel( out / cuda_name, cuda_files )
    for w in ( out / src.name, out / cuda_name ):
        print( f"{ w.stat().st_size / 1e6:7.1f} MB  { w }" )
    print( f"dropped { len( dropped ) } file(s) of { a.drop }" )


if __name__ == "__main__":
    main()
