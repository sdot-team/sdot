"""The matrix against finite differences of the masses, on a smooth density"""
import numpy
from sdot.PowerDiagram import PowerDiagram
from laplacian import Laplacian
from targets import ImageTarget, image, pixel_grid_test

if __name__ == "__main__":
    rng = numpy.random.default_rng( 1 )
    n = 200
    x = rng.random( ( n, 2 ) )
    grid = pixel_grid_test( 64 )
    for name, w in ( ( "w = 0", numpy.zeros( n ) ), ( "w random", rng.normal( 0, 2e-4, n ) ) ):
        T = ImageTarget( grid )
        M = Laplacian( x, w, image( grid ) )
        d = rng.normal( size = n )
        e = 1e-6
        fd = ( T.masses( x, w + e * d ) - T.masses( x, w - e * d ) ) / ( 2 * e )
        L = M.matrix()
        md = L @ d
        raw = M.diag * d - numpy.bincount( M.i, M.coeff * d[ M.j ], n )
        print( name, "sum of masses", T.masses( x, w ).sum(), "empty", M.empty.sum(), "min/max diag", M.diag.min(), M.diag.max() )
        print( "  ratio fd/M median", numpy.median( fd / md ), "rel err", numpy.linalg.norm( fd - md ) / numpy.linalg.norm( fd ), "unsymmetrized", numpy.linalg.norm( fd - raw ) / numpy.linalg.norm( fd ),
               "asym", abs( ( L - L.T ) ).max(), "i==j", ( M.i == M.j ).sum(), "j range", M.j.min(), M.j.max(), "nb", len( M.i ) )
