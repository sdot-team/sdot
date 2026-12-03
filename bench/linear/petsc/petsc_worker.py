"""One PETSc solver on the dumped systems ( `dump_systems.py` ), under `mpiexec`. Rank 0 prints one line `JSON {...}`.

    mpiexec -n 8 python petsc_worker.py mode=single files=a_3.bin gauge=null reps=3 tol=1e-6 opts="-pc_type gamg"
    mpiexec -n 8 python petsc_worker.py mode=seq files=a_0.bin,a_1.bin,... rebuild=4 guess=2 opts="-pc_type gamg"

The rows are split in contiguous blocks of the dump's order ( the BSP tree's ): neighbours in space stay on one rank.
gauge: `null` ( the constants attached as null space, iterative solvers ) or `pin` ( seed 0 struck out, SPD, as sdot's reduced system ).
"""
import sys, json, time
import numpy as np

kv = dict( a.split( "=", 1 ) for a in sys.argv[ 1: ] )
import petsc4py
petsc4py.init( kv.get( "opts", "" ).split() )
from petsc4py import PETSc
comm = PETSc.COMM_WORLD
rank, size = comm.rank, comm.size

gauge, tol = kv.get( "gauge", "null" ), float( kv.get( "tol", 1e-6 ) )
mat_type, device = kv.get( "mat", "aij" ), kv.get( "device", "cpu" )

def status_mb( key ):
    with open( "/proc/self/status" ) as f:
        return next( int( l.split()[ 1 ] ) / 1024.0 for l in f if l.startswith( key ) )

def rss():
    """the peak resident memory since the last `reset_peak` ( MB )"""
    return status_mb( "VmHWM:" )

def reset_peak():
    """the peak restarts from what is resident now, which is returned ( the loading's temporaries are not the solver's )"""
    import gc; gc.collect()
    with open( "/proc/self/clear_refs", "w" ) as f: f.write( "5" )
    return status_mb( "VmRSS:" )

def gsum( x ):
    v = PETSc.Vec().createMPI( ( 1, PETSc.DECIDE ), comm = comm ); v.setValue( rank, x ); v.assemble(); s = v.sum(); v.destroy(); return s

def gmax( x ):
    v = PETSc.Vec().createMPI( ( 1, PETSc.DECIDE ), comm = comm ); v.setValue( rank, x ); v.assemble(); s = v.max()[ 1 ]; v.destroy(); return s

def load( name ):
    """`( A, b, t_assembly )`: the rows of this rank read from the dump, then the PETSc matrix"""
    n, nnz, _ = np.fromfile( name, np.int64, 3 )
    n, nnz = int( n ), int( nnz )
    off = 24
    lo, hi = n * rank // size, n * ( rank + 1 ) // size
    row = np.fromfile( name, np.int64, hi - lo + 1, offset = off + 8 * lo );                off += 8 * ( n + 1 )
    a, z = int( row[ 0 ] ), int( row[ -1 ] )
    col = np.fromfile( name, np.uint32, z - a, offset = off + 4 * a ).astype( np.int64 );   off += 4 * nnz
    val = np.fromfile( name, np.float64, z - a, offset = off + 8 * a );                     off += 8 * nnz
    dia = np.fromfile( name, np.float64, hi - lo, offset = off + 8 * lo );                  off += 8 * n
    b   = np.fromfile( name, np.float64, hi - lo, offset = off + 8 * lo )
    i   = np.repeat( np.arange( lo, hi ), np.diff( row ) )
    I = np.concatenate( [ i, np.arange( lo, hi ) ] ); J = np.concatenate( [ col, np.arange( lo, hi ) ] ); V = np.concatenate( [ -val, dia ] )
    n_glob, lo2, hi2 = n, lo, hi
    if gauge == "pin":
        k = ( I > 0 ) & ( J > 0 )
        I, J, V = I[ k ] - 1, J[ k ] - 1, V[ k ]
        n_glob, lo2, hi2 = n - 1, max( lo - 1, 0 ), hi - 1
        if lo == 0: b = b[ 1: ]
    o = np.lexsort( ( J, I ) )
    I, J, V = I[ o ], J[ o ], V[ o ]
    ptr = np.zeros( hi2 - lo2 + 1, np.int32 ); np.cumsum( np.bincount( I - lo2, minlength = hi2 - lo2 ), out = ptr[ 1: ] )
    J = J.astype( np.int32 )
    comm.barrier(); t = time.perf_counter()
    A = PETSc.Mat().create( comm ); A.setSizes( ( ( hi2 - lo2, n_glob ), ( hi2 - lo2, n_glob ) ) ); A.setType( mat_type )
    A.setPreallocationCSR( ( ptr, J, V ) )
    A.assemble()
    A.setOption( PETSc.Mat.Option.SYMMETRIC, True )
    if gauge == "pin": A.setOption( PETSc.Mat.Option.SPD, True )
    comm.barrier(); t = time.perf_counter() - t
    B = A.createVecLeft(); B.setArray( b )
    if gauge == "null":
        ns = PETSc.NullSpace().create( constant = True, comm = comm )
        A.setNullSpace( ns ); ns.remove( B )
    return A, B, t

def make_ksp():
    k = PETSc.KSP().create( comm )
    k.setType( "cg" ); k.setNormType( PETSc.KSP.NormType.UNPRECONDITIONED )
    k.setTolerances( rtol = tol, max_it = int( kv.get( "max_it", 5000 ) ) )
    k.setFromOptions()
    return k

def sync():
    if device == "cuda":                             # a scalar read back: the pending kernels are done
        pass
    comm.barrier()

def start( A, B, U ):
    """`x0 = U ( U^t A U )^-1 U^t b`, the Galerkin projection on the last solutions ( sdot's recycling, `Multigrid.h` )"""
    x = B.duplicate(); x.set( 0.0 )
    if U:
        AU = [ ]
        for u in U: v = B.duplicate(); A.mult( u, v ); AU.append( v )
        G = np.array( [ [ u.dot( v ) for v in AU ] for u in U ] ); g = np.array( [ u.dot( B ) for u in U ] )
        c = np.linalg.lstsq( G, g, rcond = 1e-12 )[ 0 ]
        for a, u in zip( c, U ): x.axpy( float( a ), u )
        for v in AU: v.destroy()
    return x

def true_residual( A, B, x ):
    r = B.duplicate(); A.mult( x, r ); r.axpy( -1.0, B ); v = r.norm() / B.norm(); r.destroy(); return v

files = kv[ "files" ].split( "," )
res = { "ranks": size, "mode": kv[ "mode" ], "gauge": gauge, "opts": kv.get( "opts", "" ) }
try:
    if kv[ "mode" ] == "single":
        A, B, t_asm = load( files[ 0 ] )
        base = reset_peak(); runs = []
        for _ in range( int( kv.get( "reps", 3 ) ) ):
            x = B.duplicate(); x.set( 0.0 )
            k = make_ksp(); k.setOperators( A )
            sync(); t0 = time.perf_counter(); k.setUp(); sync(); t1 = time.perf_counter()
            k.solve( B, x ); x.norm(); sync(); t2 = time.perf_counter()
            runs.append( ( t1 - t0, t2 - t1, k.getIterationNumber(), int( k.getConvergedReason() ), true_residual( A, B, x ) ) )
            k.destroy(); x.destroy()
        best = min( runs, key = lambda r: r[ 0 ] + r[ 1 ] )
        res.update( n = A.getSize()[ 0 ], nnz = int( A.getInfo()[ "nz_used" ] ), t_asm = t_asm, t_setup = best[ 0 ], t_solve = best[ 1 ], t_total = best[ 0 ] + best[ 1 ],
                    its = best[ 2 ], reason = best[ 3 ], true_rel = best[ 4 ], mem_mb = gsum( rss() - base ), t_first = runs[ 0 ][ 0 ] + runs[ 0 ][ 1 ] )
    else:
        rebuild = int( kv.get( "rebuild", 1 ) )
        recycle, U = 0 if "preonly" in kv.get( "opts", "" ) else int( kv.get( "recycle", 2 ) ), [ ]   # ( a direct solver takes no start )
        per = [ ]; k = None; base = None
        for s, f in enumerate( files ):
            A, B, t_asm = load( f )
            if base is None: base = reset_peak()
            if k is None: k = make_ksp()
            k.setOperators( A )
            k.getPC().setReusePreconditioner( s % rebuild != 0 )
            sync(); t0 = time.perf_counter(); k.setUp(); sync(); t1 = time.perf_counter()
            x = start( A, B, U ); k.setInitialGuessNonzero( bool( U ) )
            k.solve( B, x ); x.norm(); sync(); t2 = time.perf_counter()
            if recycle: U = [ x ] + U[ :recycle - 1 ]
            per.append( dict( t_asm = t_asm, t_setup = t1 - t0, t_solve = t2 - t1, its = k.getIterationNumber(), reason = int( k.getConvergedReason() ), true_rel = true_residual( A, B, x ) ) )
        res.update( n = A.getSize()[ 0 ], per = per, t_setup = sum( p[ "t_setup" ] for p in per ), t_solve = sum( p[ "t_solve" ] for p in per ),
                    t_asm = sum( p[ "t_asm" ] for p in per ), its = sum( p[ "its" ] for p in per ), true_rel = max( p[ "true_rel" ] for p in per ),
                    reason = min( p[ "reason" ] for p in per ), mem_mb = gsum( rss() - base ) )
        res[ "t_total" ] = res[ "t_setup" ] + res[ "t_solve" ]
except Exception as e:
    res[ "error" ] = str( e )[ :400 ]
if rank == 0:
    print( "JSON " + json.dumps( res ), flush = True )
