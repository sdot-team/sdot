"""WHAT THE CARD'S SOLVE TAKES FROM THE CARD, and the check made before it starts.

The card's `SdotPlanNd` ( `gpu/Newton2D.cuh` ) takes its buffers DURING its ffi call, from XLA's pool ( loom's `Scratch`,
`ffi::ScratchAllocator` ). When the pool cannot give them, XLA's BFC allocator does not say no at once: it waits ~10 s for
memory that another stream might free ( `AllocatorRetry` ), and only then refuses. loom makes the first refusal of a call
final ( the pool is not asked again: one wait per call, then a `RESOURCE_EXHAUSTED` error that says how much was refused
and what the call had taken ) -- but the clear error should come at once, with what to do. Hence this model: what the
solve takes, per buffer, from the sizes `Newton2D.cuh` asks for ( `card_solve_bytes` ), checked against what the pool
has left before anything is launched ( `check_card_memory` ).

The model follows the C++ take by take ( the comments name the C++ objects ); the only part that depends on the data is
the coarse matrices of the multigrid ( taken while it runs, `CardLinear::csr_room` ), counted per fine unknown as measured
on the uniform cloud. `stats[ "scratch_bytes" ]` is what a solve really took: `test_SdotPlanNd` holds the model to it.
"""
import math
import os

#: the cells of a diagram the float kernel's finish store holds ( `Cell2D.cuh::DEFER_CAP`, `SDOT_CARD_DEFER_CAP` ): past
#: it, the first pass runs by chunks
DEFER_CAP = int( os.environ.get( "SDOT_CARD_DEFER_CAP", "0" ) or 0 ) or 1 << 20
#: vertices per cell kept by the cells for the step ( `Cell2D.cuh::EDGE_CAP` )
EDGE_CAP = 16
#: vertex slots per cell of the finish store ( `Cell2D.cuh::RD` )
RD = 12
#: bytes of a node record ( `Cell2D.cuh::Node< true, TR >`, 16-aligned ) and of the majorants' work per node
#: ( `Majorant2D.cuh::MajStats`, `MajRed` )
NODE_BYTES, MAJ_BYTES = 48, 104 + 24
#: the same in 3D ( `Cell3D.cuh::Node< true, TR >`, `Majorant3D.cuh::MajStatsN< 3 >`, `MajRed` )
NODE_BYTES_3D, MAJ_BYTES_3D = 48, 152 + 24
#: the coarse matrices of the card multigrid ( the smoothed level's `P`, `P^T`, the Galerkin products, with the 25 % room
#: of `csr_room` ): entries per FINE unknown, measured on the uniform cloud ( 1e6 seeds: 86 MB of float entries )
MG_COARSE_ENTRIES = 11.0
#: ... and in 3D ( a denser graph, 15.5 neighbours per seed, but packets of 8: `SdotPlanNd._CARD_MG_PACK` ), measured on the
#: uniform cloud ( 2e5 seeds, float and double levels: 11.2 )
MG_COARSE_ENTRIES_3D = 11.0
#: the reduction slot of the flexible CG's five sums ( `Linear2D.cuh::CardLinear::w5`, `WideSlot< FcgSum5 >`: `WIDE_GRID` partials
#: and the result, each `take` 16 bytes of alignment more )
FCG_SUM5_BYTES = ( 272 + 1 ) * 40 + 2 * 16
#: THE CLASSICAL COARSENING ( `Tuning( mg_classical = True )`, `CardLinear::build_classical`, an option ): the levels are made as
#: their sizes are known ( `make_level`: `m + m / 4 + 64` rows of room ), so the model takes a coarsening ratio per level ( PMIS )
#: and the entries of the transfers and coarse matrices per fine unknown, fitted on the uniform cloud ( 2e5 seeds, float levels, lmo
#: 2026-12-08, `exp_card_mem_model.py`: 2D 1409 bytes per seed taken, 1408 modelled; 3D 2489, 2489 )
CLASSICAL_RATIO = { 2: 0.3, 3: 0.25 }
CLASSICAL_ENTRIES = { 2: 14.0, 3: 23.5 }


def _levels( n, shift, stop ):
    """the sizes of the multigrid's levels ( `CardLinear::prepare` )"""
    sizes, m = [ n ], n
    while m > stop and len( sizes ) < 24:
        m = ( m + ( 1 << shift ) - 1 ) >> shift
        sizes.append( m )
    return sizes


def card_solve_bytes( n, nb_nodes = None, precision = "mixed", linear = "mg", mg_float = True, recycle = 2, shift = 2, smoothed = 1,
                      stop = 64, overflow_bytes = 0, max_iter = 100, keep_weights = False, jitted = False, dim = 2, classical = False,
                      watch = True, scaled_rows = True ):
    """the bytes the card's solve of `n` seeds takes, PER PART: a dict `{ name: bytes }`. `nb_nodes`: the tree's ( `None`: the
    one `AaBsp` builds for `n` ); `precision`: the kernels ( `fp32`, `fp64`, `mixed` -- `auto` is `mixed` on the card );
    `linear`: `mg`, `cg` or `host`; `overflow_bytes`: the fourth pass's slots ( `Cell2D.cuh::Overflow`, given by the caller
    who chose them ). The parts `tree` and `outputs` are the XLA buffers of the calls, the others the solve's scratch.

    `jitted`: the check runs while TRACING, so `memory_stats()` cannot see the program's own buffers, which XLA takes when the
    program starts: its arguments and constants ( the positions and the masses, traced or not ), the masses normalized, the
    weights it returns. The part `jitted program` counts them from the shapes, 40 bytes per seed: measured on the card at
    1e7 seeds ( `memory_analysis()` of the jitted solve: 1355 MB of XLA buffers where `tree` + `outputs` say 1000 ).

    `dim = 3`: the 3D solve ( `Cell3D.cuh`'s cards, no finish store nor edges, denser facets ). `classical`: the multigrid's
    levels by the classical coarsening ( `Tuning( mg_classical )` ). `watch`: the true residual's watch of the multigrid's solves
    ( `Tuning( mg_watch )`, on by default ), which keeps their best iterate ( `n` doubles ) when the rows are scaled -- the cells'
    masses over decades, which only the solve sees: `scaled_rows = True` counts it ( what the check before the call must do ),
    `False` leaves it out ( a uniform cloud )."""
    from .AaBsp import AaBsp
    from .SdotPlanNd import card_facet_capacity
    n = int( n )
    N = int( nb_nodes ) if nb_nodes is not None else AaBsp.max_nb_nodes_for( n )
    tr = 4 if n <= 2 ** 31 - 9 else 8
    fcap = card_facet_capacity( n, dim )
    float_first = precision in ( "fp32", "mixed", "auto" )
    p = {}
    p[ "overflow slots" ] = int( overflow_bytes )
    if int( dim ) == 3:
        return _card_solve_bytes_3d( p, n, N, tr, fcap, precision, linear, mg_float, recycle, shift, smoothed, stop, max_iter, keep_weights, jitted,
                                     classical, watch and scaled_rows )
    # the card ( `Card::prepare` ): nodes, packed seeds ( float4 + float2 or double2 + double ), two lists, the finish store
    cells = NODE_BYTES * N + 24 * n + 2 * tr * n
    if float_first:
        m = min( n, DEFER_CAP )
        cells += ( 8 + tr ) * RD * m + 4 * m
    if precision in ( "mixed", "auto" ):
        cells += 24 * n                                  # the double kernel's seeds ( it borrows the rest )
    p[ "cells" ] = cells
    p[ "facets" ] = ( 2 * tr + 8 ) * fcap                # one COO for both slots
    p[ "diagram slots" ] = 2 * ( 8 + EDGE_CAP * tr + 4 ) * n   # measures, edges, their counts
    p[ "majorants" ] = MAJ_BYTES * N
    p[ "newton vectors" ] = 5 * 8 * n                    # nu, w, w2, d, b
    p[ "laplacian" ] = 8 * ( n + 1 ) + 2 * fcap * ( tr + 8 ) + 8 * n + 2 * 8 * ( n + 1 )   # row, col, val, dia; `LapWork`
    # the linear solver ( `CardLinear::prepare` ): the vectors that live within a solve ( the flexible CG's r, z, p, q; the
    # fine level's input, output and diagonal in float ) are carved from the COO, which is free during a solve
    p[ "linear solver" ] = _linear_bytes( n, fcap, linear, mg_float, recycle, shift, smoothed, stop, MG_COARSE_ENTRIES, classical,
                                          watch and scaled_rows, 2 )
    # the XLA buffers: the tree's tensors ( `AaBsp` ) and the solve's outputs ( and its inputs: the target, the start )
    p[ "tree" ] = 24 * n + ( 32 + 16 + 24 ) * N
    p[ "outputs" ] = ( 8 + 8 + 16 + 8 + 8 + 8 ) * n + 24 * N + ( ( int( max_iter ) + 1 ) * 8 * n if keep_weights else 0 )
    if jitted:
        p[ "jitted program" ] = ( 16 + 8 + 8 + 8 ) * n          # positions, masses, normalized masses, the weights returned
    return p


def _linear_bytes( n, fcap, linear, mg_float, recycle, shift, smoothed, stop, coarse_entries, classical = False, best = False, dim = 2 ):
    """the linear solver's part ( `CardLinear::prepare`, then the levels `build` takes ), see `card_solve_bytes`. `best`: the
    best iterate of the watched solves ( `CardLinear::xb`, `n` doubles, taken at the first solve whose rows are scaled )"""
    if linear in ( "cg", "host" ):
        return 0
    tv = 4 if mg_float else 8
    lin = 16 * int( recycle ) * n                        # the recycled solutions and their products
    if mg_float:
        lin += 2 * fcap * 4                              # the fine level's values in float
    lin += FCG_SUM5_BYTES                                # the flexible CG's reduction of five sums
    if best:
        lin += 8 * n
    stop = min( max( int( stop ), 16 ), 2048 )
    if classical:
        # the fine level alone in `prepare`; the work of PMIS ( `amg_rmt`, `amg_w`, `amg_st`, `amg_fl`, `amg_ci` ); then each coarse
        # level by `make_level` ( 14 vectors and its rows, with room ) and the rows of `P` and `P^T` ( with room ), while the
        # coarsening goes; the entries ( `P`, `P^T`, the Galerkin products ) per fine unknown
        lin += 7 * tv * n + ( tv + 8 + 1 + 1 + 8 ) * n
        m, ratio = n, CLASSICAL_RATIO[ int( dim ) ]
        for _ in range( 23 ):
            if m <= stop:
                break
            c = max( int( m * ratio ), 1 )
            room = c + c // 4 + 64
            lin += ( 14 * tv + 8 ) * room + 8 * ( m + m // 4 + 64 ) + 8 * room
            m = c
        lin += int( CLASSICAL_ENTRIES[ int( dim ) ] * ( 4 + tv ) * n * 1.25 )
        return lin
    sizes = _levels( n, int( shift ), stop )
    lin += 7 * tv * sizes[ 0 ] + sum( ( 14 * tv + 8 ) * m for m in sizes[ 1: ] )
    lin += sum( 8 * ( sizes[ l ] + 1 ) + 8 * ( sizes[ l + 1 ] + 1 ) for l in range( min( int( smoothed ), len( sizes ) - 1 ) ) )
    lin += int( coarse_entries * ( 4 + tv ) * n )
    return lin


def _card_solve_bytes_3d( p, n, N, tr, fcap, precision, linear, mg_float, recycle, shift, smoothed, stop, max_iter, keep_weights, jitted,
                          classical = False, best = False ):
    """`card_solve_bytes` in 3D: the same takes as `Newton2D.cuh::solve` with `Cell3D.cuh`'s cards"""
    # the cards ( `gpu3d::Card::prepare` ): node records, the packed seeds ( 32 bytes, both kernels ), two lists; mixed: the
    # double kernel's seeds ( it borrows the rest ); the moments' card borrows everything
    cells = NODE_BYTES_3D * N + 32 * n + 2 * tr * n
    if precision in ( "mixed", "auto" ):
        cells += 32 * n
    p[ "cells" ] = cells
    p[ "facets" ] = ( 2 * tr + 8 ) * fcap
    p[ "diagram slots" ] = 2 * 8 * n                     # the measures of the two slots ( no edges in 3D )
    p[ "majorants" ] = MAJ_BYTES_3D * N
    p[ "newton vectors" ] = 5 * 8 * n
    p[ "laplacian" ] = 8 * ( n + 1 ) + 2 * fcap * ( tr + 8 ) + 8 * n + 2 * 8 * ( n + 1 )
    p[ "linear solver" ] = _linear_bytes( n, fcap, linear, mg_float, recycle, shift, smoothed, stop, MG_COARSE_ENTRIES_3D, classical, best, 3 )
    p[ "tree" ] = 32 * n + ( 48 + 24 + 8 ) * N
    p[ "outputs" ] = ( 8 + 8 + 24 + 8 + 8 + 8 ) * n + 32 * N + ( ( int( max_iter ) + 1 ) * 8 * n if keep_weights else 0 )
    if jitted:
        p[ "jitted program" ] = ( 24 + 8 + 8 + 8 ) * n
    return p


def card_pool():
    """`( limit, in_use )`: the bytes of XLA's pool on the current card, and those in use ( `None` if they cannot be read: not
    jax, or a pool without statistics )"""
    try:
        import loom
        import jax
        dev_id = int( getattr( loom.resolved_device(), "device_id", 0 ) or 0 )
        devs = [ d for d in jax.devices() if d.platform == "gpu" ]
        dev = next( ( d for d in devs if d.id == dev_id ), devs[ 0 ] if devs else None )
        st = dev.memory_stats() if dev is not None else None
        if not st or "bytes_limit" not in st:
            return None
        return int( st[ "bytes_limit" ] ), int( st.get( "bytes_in_use", 0 ) )
    except Exception:
        return None


def check_card_memory( n, **kw ):
    """raises a `MemoryError` when the card's solve of `n` seeds ( `card_solve_bytes( n, **kw )` ) does not fit in what XLA's
    pool has left -- at once, rather than XLA's ten seconds of waiting followed by a refusal from inside the call. Returns
    the parts ( `None` when the pool cannot be read: then only the call can tell ). `SDOT_CARD_MEMORY_CHECK=0` skips it."""
    if os.environ.get( "SDOT_CARD_MEMORY_CHECK", "1" ) == "0":
        return None
    pool = card_pool()
    if pool is None:
        return None
    limit, in_use = pool
    parts = card_solve_bytes( n, **kw )
    need, free = sum( parts.values() ), limit - in_use
    if need <= free:
        return parts
    # how many seeds would fit ( the model is affine in `n` but for the tree's steps: bisection )
    lo, hi = 0, int( n )
    while hi - lo > max( 1, lo // 100 ):
        mid = ( lo + hi ) // 2
        if sum( card_solve_bytes( mid, **{ **kw, "nb_nodes": None } ).values() ) <= free: lo = mid
        else: hi = mid
    gb = lambda b: f"{ b / 1e9 :.2f} GB"
    top = ", ".join( f"{ k } { v / n :.0f}" for k, v in sorted( parts.items(), key = lambda kv: -kv[ 1 ] )[ :5 ] )
    hints = [ f"solve fewer seeds ( about { lo :.3g} fit )" ]
    if kw.get( "precision", "mixed" ) in ( "mixed", "auto" ):
        fp32 = sum( card_solve_bytes( n, **{ **kw, "precision": "fp32" } ).values() )
        hints.append( f"use precision = 'fp32' ( { gb( fp32 ) }, but the float kernel alone may stagnate on degenerate clouds )" )
    hints += [ f"give XLA more of the card ( XLA_PYTHON_CLIENT_MEM_FRACTION, before jax starts: 0.75 by default; the pool is "
               f"{ gb( limit ) } )", "free the arrays the program keeps on the card", "or solve on the CPU ( LOOM_DEVICE=cpu )" ]
    raise MemoryError( f"SdotPlanNd on the card: the solve of { n } seeds needs about { gb( need ) } of the card ( { need / n :.0f} "
                       f"bytes per seed; the largest parts, bytes per seed: { top } ) and XLA's pool has { gb( free ) } left "
                       f"( { gb( limit ) }, { gb( in_use ) } in use ). " + "; ".join( hints ) +
                       ". ( The estimate: `sdot.CardMemory.card_solve_bytes`; SDOT_CARD_MEMORY_CHECK=0 skips this check, the call "
                       "then fails by itself after XLA's ten seconds of waiting. )" )
