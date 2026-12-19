"""The right-hand side of the Newton: the plain gap of mass, or its logarithm ( `sdotplan/Newton.h`, "The residual" )

With one density, Newton on `log( a / nu ) = c` is `M d = a ( c - log( a / nu ) )`: a crushed cell asks for a fraction of its gap
only. With two densities, what crushes a cell is read in either of them:
  - `log`: in the EXACT one, the formula as it is: a cell with no exact mass asks for nothing;
  - `log-spread`: in the SPREAD one: the gap `nu - a` times `r( f ) = f log f / ( f - 1 )`, `f` the mass of the cell in the spread
    density over its target. The same thing when the two densities are equal; `r( 1 ) = 1`, `r( 0 ) = 0`."""

import numpy

KINDS = ( "lin", "log", "log-spread" )


class Residual:
    """`kind` far from the solution and while cells are crushed, the plain gap otherwise ( `NewtonRules.h::ResidualRule` )"""

    def __init__( self, kind, switch = 2.0, crush = 1e-2 ):
        assert kind in KINDS
        self.kind, self.switch, self.crush = kind, switch, crush
        self.far = kind != "lin"

    def rhs( self, a, nu, fill ):
        worst = numpy.abs( a / nu - 1 ).max()
        self.far = self.far and worst > self.switch
        if self.kind == "lin" or not ( self.far or fill.min() < self.crush ):
            return nu - a
        return log_exact( a, nu ) if self.kind == "log" else log_spread( a, nu, fill )


def log_exact( a, nu ):
    return balanced( -a * numpy.log( numpy.maximum( a / nu, 1e-300 ) ), a )


def log_spread( a, nu, fill ):
    f = numpy.clip( fill, 1e-300, None )
    near = numpy.abs( f - 1 ) < 1e-6
    r = numpy.where( near, 1.0, f * numpy.log( f ) / numpy.where( near, 1.0, f - 1 ) )
    return balanced( ( nu - a ) * r, nu * f )


def balanced( b, share ):
    """`b` of zero sum, what is missing spread like `share` ( the constant `c` of the log residual )"""
    return b - b.sum() * share / share.sum()
