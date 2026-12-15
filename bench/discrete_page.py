"""The data of the charts of `docs/guide/performance-discrete.md`, from the `rows.json` of `bench_discrete.py`:

    python bench/discrete_page.py docs/guide/bench/discrete.json h100=RUN_DIR/rows.json cpu=RUN_DIR/rows.json ...

`label=` names the hardware of a file ( the `device` of its rows ); without it, the rows keep their own ( `gpu` or `cpu` ). Later
files win over earlier ones for the same case. For GeomLoss and POT's Sinkhorn, whose settings were swept:
  `pick = "l1"`, `"l03"`   the fastest setting, over `m` too, whose map error is at most 1 ( 0.3 ) dirac spacing;
  `pick = "fastest"`, `"best"`  the fastest setting and the most accurate map, per `m / n`.
"""
import json
import sys


def main():
    out, files = sys.argv[ 1 ], sys.argv[ 2: ]
    cases = {}
    for f in files:
        label, sep, path = f.partition( "=" )        # ( a run's folder may hold `=` in its own name )
        if sep and "/" not in label:
            f = path
        else:
            label = ""
        for r in json.load( open( f ) ):
            if "t" not in r:
                continue
            if label:
                r = dict( r, device = label )
            cases[ tuple( r.get( k ) for k in ( "method", "n", "d", "m", "device", "blur", "scaling" ) ) ] = r

    groups = {}
    for r in cases.values():
        groups.setdefault( ( r[ "method" ], r[ "n" ], r[ "d" ], r[ "m" ] // r[ "n" ], r[ "device" ] ), [ ] ).append( r )

    rows = [ ]

    def add( r, pick ):
        rows.append( dict( env = "lmo", job = "discrete", kind = "gpu", status = "PASS",
                           params = dict( method = r[ "method" ], n = r[ "n" ], dim = r[ "d" ], ratio = r[ "m" ] // r[ "n" ], device = r[ "device" ], pick = pick ),
                           results = dict( n = r[ "n" ], dim = r[ "d" ], m = r[ "err_map" ], error = r[ "err_map" ], cost_error = r[ "err_w2" ],
                                           t_total_wall = r[ "t" ], gpu_gb = r[ "gpu_gb" ], blur = r[ "blur" ], scaling = r[ "scaling" ] ) ) )

    for ( method, *_ ), rs in sorted( groups.items(), key = str ):
        if method == "sdot":
            add( rs[ 0 ], "exact" )
            continue
        measured = [ r for r in rs if r[ "err_map" ] is not None ]
        if measured:
            add( min( measured, key = lambda r: r[ "err_map" ] ), "best" )
        add( min( rs, key = lambda r: r[ "t" ] ), "fastest" )

    # the fastest setting that reaches a given accuracy, the number of points of the target being one of the settings
    swept = {}
    for r in cases.values():
        if r[ "method" ] != "sdot" and r[ "err_map" ] is not None:
            swept.setdefault( ( r[ "method" ], r[ "n" ], r[ "d" ], r[ "device" ] ), [ ] ).append( r )
    for _, rs in sorted( swept.items(), key = str ):
        for pick, level in ( ( "l1", 1.0 ), ( "l03", 0.3 ) ):
            ok = [ r for r in rs if r[ "err_map" ] <= level ]
            if ok:
                add( min( ok, key = lambda r: r[ "t" ] ), pick )

    hw = dict( host = "lmo", cpu = "Intel(R) Xeon(R) W-2145 CPU @ 3.70GHz", cores = 16, physical_cores = 8, ram_gb = 31.0,
               gpus = "NVIDIA GeForce RTX 2080 Ti, 11264 MiB" )
    data = dict( name = "discrete", updated = "2026-12-14", envs = { "lmo": dict( kinds = { "gpu": dict( hw = hw ) }, stamp = "2026-12-14" ) }, rows = rows )
    with open( out, "w" ) as f:
        json.dump( data, f, indent = 1 )
    print( len( rows ), "rows" )


if __name__ == "__main__":
    main()
