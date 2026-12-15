"""HIGH-ORDER DERIVATIVES OF THE WEIGHTS IN THE WIDTH ( the asymptotic numerical method of Potier-Ferry ), for the direct
discrete-discrete solve ( `bench_discrete_gaussians.py` ).

At a converged stage `( w0, s0 )` the mass error `F( w, s ) = measures( w, s ) - nu` vanishes. Writing the solution branch as
`w( a ) = w0 + sum_k w_k a^k`, `s = s0 + a`, the order `k` of `F( w( a ), s0 + a ) = 0` is `H w_k = - g_k`, with the SAME
Hessian `H = dF/dw` at every order and `g_k` the coefficient of `a^k` of `F` built with the lower orders only.

  * `H v` is a central difference of the plan's own mass error ( one diagram each ), the system a conjugate gradient;
  * `g_k` is read from `F` sampled at Chebyshev nodes `a in [ -r, r ]` ( a plan at each width, no iteration ) and fitted by a
    polynomial: no derivative of the code is needed, only its masses.

The next width is then predicted by the truncated series of each order, and by a Pade approximant of each weight ( the
rational form that goes past the radius of the series ). The prediction is judged by the error it leaves
( `max |F| / nu` ) and by the Newton iterations the next stage needs from it.

    errand run -o --env lmo-torch --cpus 16 --ram 16G sdot-ffi/bench/bench_discrete_gaussians_anm.py --ns=1000
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

if "cpu" in os.environ.get( "ANM_DEVICE", "cpu" ):
    os.environ.setdefault( "LOOM_DEVICE", "cpu" )

import numpy
from scipy.sparse.linalg import LinearOperator, cg

from sdot import Iterative, OtProblem, SumOfDiracs, SumOfGaussians

sys.path.insert( 0, str( Path( __file__ ).parent ) )
from bench_discrete_continuation import clouds, host
from bench_discrete_gaussians import solve


def plan_at( x, y, s, w ):
    """a plan at width `s` whose mass error can be asked at any weights ( no iteration )"""
    density = SumOfGaussians( y, numpy.full( len( y ), s ), support_sigmas = None, support_box = ( [ 0.0, 0.0 ], [ 1.0, 1.0 ] ) )
    return OtProblem( SumOfDiracs( x ), density ).solve( Iterative( weights0 = w, continuation = "never", on_failure = "ignore", max_iter = 0 ) )


def mass_error( x, y, s, w ):
    p = plan_at( x, y, s, w )
    return host( p.residual( w ) ).reshape( -1 ), p


def series( x, y, s0, w0, order, radius, h, report ):
    """`[ w0, w_1 .. w_order ]` of the branch at `( w0, s0 )`; `report` gets the diagrams counted"""
    F0, plan = mass_error( x, y, s0, w0 )
    nu = float( numpy.abs( host( plan.target_masses ) ).mean() )
    count = [ 1 ]
    step = 1e-4 * h * h

    def Hv( v ):
        v = numpy.asarray( v ).reshape( -1 )
        nv = numpy.abs( v ).max()
        if nv == 0:
            return numpy.zeros_like( v )
        d = step / nv
        count[ 0 ] += 2
        return ( host( plan.residual( w0 + d * v ) ) - host( plan.residual( w0 - d * v ) ) ).reshape( -1 ) / ( 2 * d )

    H = LinearOperator( ( len( w0 ), len( w0 ) ), matvec = Hv, dtype = float )
    W = [ w0 ]
    for k in range( 1, order + 1 ):
        M = 2 * k + 3                                           # samples: more than the unknown orders of the fit
        t = numpy.cos( numpy.pi * ( numpy.arange( M ) + 0.5 ) / M )                     # Chebyshev nodes in [ -1, 1 ]
        Fs = []
        for ti in t:
            a = radius * ti
            wa = W[ 0 ] + sum( W[ j ] * a ** j for j in range( 1, len( W ) ) )
            Fs.append( mass_error( x, y, s0 + a, wa )[ 0 ] )
            count[ 0 ] += 1
        V = numpy.vander( t, M, increasing = True )
        coef = numpy.linalg.solve( V, numpy.array( Fs ) )                                # [ M, n ] in powers of t
        g = coef[ k ] / radius ** k
        g = g - g.mean()                                        # the masses sum to a constant: the range of H excludes it
        sol, info = cg( H, -g, rtol = 1e-9, maxiter = 400 )
        W.append( sol - sol.mean() )
    report.append( count[ 0 ] )
    return W, nu


def poly( W, a, order ):
    return W[ 0 ] + sum( W[ j ] * a ** j for j in range( 1, order + 1 ) )


def pade( W, a, L, M ):
    """componentwise [ L / M ] Pade of `sum W_k a^k`, evaluated at `a`"""
    C = numpy.array( W[ : L + M + 1 ] )                         # [ L + M + 1, n ]
    out = numpy.empty( C.shape[ 1 ] )
    for i in range( C.shape[ 1 ] ):
        c = C[ :, i ]
        if M == 0:
            out[ i ] = numpy.polyval( c[ ::-1 ], a )
            continue
        T = numpy.array( [ [ c[ L + r - q ] if L + r - q >= 0 else 0.0 for q in range( 1, M + 1 ) ] for r in range( 1, M + 1 ) ] )
        try:
            b = numpy.linalg.solve( T, -c[ L + 1 : L + M + 1 ] )
        except numpy.linalg.LinAlgError:
            out[ i ] = numpy.polyval( c[ : L + 1 ][ ::-1 ], a )
            continue
        num = sum( ( c[ k ] + sum( b[ q - 1 ] * c[ k - q ] for q in range( 1, min( k, M ) + 1 ) ) ) * a ** k for k in range( L + 1 ) )
        den = 1 + sum( b[ q - 1 ] * a ** q for q in range( 1, M + 1 ) )
        out[ i ] = num / den
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument( "--ns", default = "1000" )
    ap.add_argument( "--kinds", default = "uniform,clusters" )
    ap.add_argument( "--stages", type = int, default = 12, help = "widths h 2^(-k/2), k = 0 .. stages" )
    ap.add_argument( "--order", type = int, default = 6 )
    ap.add_argument( "--radius", type = float, default = 0.3, help = "sampling radius, in units of the width" )
    a = ap.parse_args()
    out = os.environ.get( "ERRAND_OUT_DIR" ) or sys.exit( "run with errand -o" )
    rows = [ ]
    solve( *clouds( "uniform", 500, numpy.random.default_rng( 1 ) ), 0.02 )        # compilations, out of the timings
    K = a.order
    for kind in a.kinds.split( "," ):
        for n in ( int( float( v ) ) for v in a.ns.split( "," ) ):
            x, y = clouds( kind, n, numpy.random.default_rng( 0 ) )
            h = n ** -0.5
            w, _, st, _ = solve( x, y, h )
            for k in range( 1, a.stages + 1 ):
                s0, s1 = h * 2.0 ** ( -( k - 1 ) / 2 ), h * 2.0 ** ( -k / 2 )
                t0, rep = time.perf_counter(), [ ]
                W, nu = series( x, y, s0, w, K, a.radius * s0, h, rep )
                t_series = time.perf_counter() - t0
                da = s1 - s0
                variants = { "warm": w, **{ f"poly{ o }": poly( W, da, o ) for o in range( 1, K + 1 ) },
                             f"pade{ K // 2 }/{ K // 2 }": pade( W, da, K // 2, K // 2 ), f"pade{ K - 1 }/1": pade( W, da, K - 1, 1 ) }
                best = None
                for name, w1 in variants.items():
                    err = float( numpy.abs( mass_error( x, y, s1, w1 )[ 0 ] ).max() / nu )
                    w2, bar, st2, _ = solve( x, y, s1, w1, "never" )
                    ok = str( st2[ "status" ] ) == "converged"
                    rows.append( dict( kind = kind, n = n, k = k, c = s1 / h, variant = name, err0 = err, status = str( st2[ "status" ] ),
                                       nb_iter = int( st2[ "nb_iter" ] ), nb_diag = int( st2[ "nb_diag" ] ), series_diag = rep[ 0 ], t_series = t_series ) )
                    print( "  ".join( f"{ q }={ v :.4g}" if isinstance( v, float ) else f"{ q }={ v }" for q, v in rows[ -1 ].items() ), flush = True )
                    if name == "warm" and ok:
                        best = w2
                ( Path( out ) / "rows.json" ).write_text( json.dumps( rows, indent = 1 ) )
                if best is None:
                    w, _, st, _ = solve( x, y, s1 )             # the chain goes on from a cold solve
                    if str( st[ "status" ] ) != "converged":
                        break
                else:
                    w = best
