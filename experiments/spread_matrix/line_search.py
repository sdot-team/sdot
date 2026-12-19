"""The optimal step along a direction of a concave function, from its slope alone"""


def optimal_step( slope, g0, tol, max_evals = 40, max_step = 1e4 ):
    """`( t, number of slopes asked )` with `| slope( t ) | <= tol * g0`, or `t` closed in by a bracket ( a target of diracs: the slope
    is a staircase that jumps over zero ). `slope` decreases, `g0 = slope( 0 ) > 0`; it says `None` where the step is FORBIDDEN
    ( a cell disappears ): the answer is then the longest allowed step, to 10 %."""
    lo, g_lo, hi, g_hi = 0.0, g0, None, None
    t, side = 1.0, 0
    for k in range( 1, max_evals + 1 ):
        g = slope( t )
        if g is None:
            hi, g_hi = t, None
        elif abs( g ) <= tol * g0:
            return t, k
        elif g > 0:
            if side > 0 and g_hi is not None: g_hi /= 2 # ( Illinois: the end that does not move counts for half )
            lo, g_lo, side = t, g, 1
        else:
            if side < 0: g_lo /= 2
            hi, g_hi, side = t, g, -1
        if hi is None:
            if t >= max_step:
                return t, k
            t *= 4
        elif hi - lo <= ( 0.1 if g_hi is None else 0.1 * tol ) * hi:
            return lo, k
        elif g_hi is None:
            t = 0.5 * ( lo + hi ) if lo > 0 else 0.25 * hi
        else:
            t = ( lo * -g_hi + hi * g_lo ) / ( g_lo - g_hi )
            t = min( max( t, lo + 0.02 * ( hi - lo ) ), hi - 0.02 * ( hi - lo ) )
    return lo, max_evals
