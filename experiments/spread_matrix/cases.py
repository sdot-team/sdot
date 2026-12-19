"""The hard targets: `case( name, n )`, with `n` equal seeds uniform in the unit square"""

from dataclasses import dataclass

import numpy

from targets import DiracTarget, ImageTarget, Target, histogram

CASES = ( "bumps", "filaments", "diracs-uniform", "diracs-clusters", "pixels-uniform", "pixels-clusters", "mixed" )


@dataclass
class Problem:
    name   : str
    x      : numpy.ndarray
    nu     : numpy.ndarray
    target : Target

    def blurred( self, sigma, floor ):
        """the same seeds, the target itself blurred"""
        from targets import blurred_grid
        return Problem( f"{ self.name } blurred", self.x, self.nu, ImageTarget( blurred_grid( self.target.grid, sigma ) + floor ) )


def case( name, n, seed = 0 ):
    """`pixels-*`: the diracs of `diracs-*`, each spread on ONE pixel of a grid ( nothing elsewhere ); `name@2048`: its resolution ( bumps,
    filaments: 512 by default, as in the first campaigns )"""
    name, _, resolution = name.partition( "@" )
    resolution = int( resolution or 1024 )
    rng = numpy.random.default_rng( seed )
    x = rng.random( ( n, 2 ) )
    target = {
        "bumps"          : lambda: ImageTarget( bumps( resolution // 2 if resolution == 1024 else resolution ) ),
        "filaments"      : lambda: ImageTarget( filaments( resolution // 2 if resolution == 1024 else resolution ) ),
        "diracs-uniform" : lambda: DiracTarget( rng.random( ( n, 2 ) ) ),
        "diracs-clusters": lambda: DiracTarget( clusters( n, rng ) ),
        "pixels-uniform" : lambda: ImageTarget( histogram( rng.random( ( n, 2 ) ), resolution ) ),
        "pixels-clusters": lambda: ImageTarget( histogram( clusters( n, rng ), resolution ) ),
        "mixed"          : lambda: ImageTarget( mixed( n, rng, resolution ) ),
    }[ name ]()
    return Problem( name, x, numpy.full( n, 1 / n ), target )


def pixel_centers( size ):
    c = ( numpy.arange( size ) + 0.5 ) / size
    return numpy.meshgrid( c, c, indexing = "ij" )


def bumps( size = 512, sigma = 0.02 ):
    """four narrow gaussians, nothing between them ( the `gauss4` of `bench/cases.py` )"""
    X, Y = pixel_centers( size )
    res = numpy.zeros( ( size, size ) )
    for cx, cy, s, m in ( ( 0.26, 0.30, 1.0, 0.35 ), ( 0.72, 0.26, 0.7, 0.25 ), ( 0.34, 0.74, 1.3, 0.25 ), ( 0.76, 0.70, 1.0, 0.15 ) ):
        s = s * sigma
        res += m / s ** 2 * numpy.exp( -( ( X - cx ) ** 2 + ( Y - cy ) ** 2 ) / ( 2 * s * s ) )
    return res


def filaments( size = 512, width = 0.006 ):
    """a ring, a slanted line and a disk, a zero density elsewhere"""
    X, Y = pixel_centers( size )
    ring = numpy.abs( numpy.hypot( X - 0.65, Y - 0.62 ) - 0.25 ) < width / 2
    line = numpy.abs( Y - 0.15 - 0.2 * X ) < width / 2
    disk = numpy.hypot( X - 0.2, Y - 0.75 ) < 0.04
    return ( ring | line | disk ).astype( float )


def mixed( n, rng, size ):
    """a third of the mass in a flat zone, a third in lines 3 pixels wide, a third in diracs of one pixel ( each the mass of a cell );
    nothing elsewhere"""
    X, Y = pixel_centers( size )
    flat = ( numpy.abs( X - 0.25 ) < 0.15 ) & ( numpy.abs( Y - 0.7 ) < 0.2 )
    ring = numpy.abs( numpy.hypot( X - 0.7, Y - 0.65 ) - 0.2 ) < 1.5 / size
    line = ( numpy.abs( Y - 0.1 - 0.25 * X ) < 1.5 / size )
    points = histogram( rng.random( ( n // 3, 2 ) ) * [ 0.5, 0.35 ] + [ 0.45, 0.02 ], size )
    return sum( part / part.sum() for part in ( flat.astype( float ), ( ring | line ).astype( float ), points ) )


def clusters( n, rng ):
    """two clusters and a thin ring ( the one of `bench/bench_discrete_continuation.py` )"""
    k = n // 3
    t = rng.random( k ) * 2 * numpy.pi
    ring = [ 0.65, 0.65 ] + 0.25 * numpy.stack( [ numpy.cos( t ), numpy.sin( t ) ], 1 ) + rng.normal( 0, 0.005, ( k, 2 ) )
    return numpy.clip( numpy.concatenate( [ rng.normal( [ 0.3, 0.3 ], 0.07, ( k, 2 ) ), ring, rng.normal( [ 0.75, 0.2 ], 0.05, ( n - 2 * k, 2 ) ) ] ), 0, 1 - 1e-12 )
