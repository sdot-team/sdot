"""The entries each stabilizer adds to the matrix, along a solve by the local one: `fill_in.py CASE N SEED`"""

import sys

import numpy

import rules
import stabilizers
from cases import case
from newton import solve

KINDS = { "L D^-1 L": stabilizers.high_frequencies( 3 ), "L": stabilizers.uniform( 3 ), "L, crushed cells": stabilizers.crushed() }


def entries( matrix ):
    m = matrix.tocsr().copy()
    m.eliminate_zeros()
    return m.nnz


if __name__ == "__main__":
    name, n, seed = sys.argv[ 1 ], int( sys.argv[ 2 ] ), int( sys.argv[ 3 ] )
    ratios = { k: [ ] for k in KINDS }
    crushed = [ ]

    def watch( voronoi, fill, err, flat ):
        M = flat().matrix()
        for k, s in KINDS.items():
            ratios[ k ].append( entries( abs( M ) + abs( s( voronoi, fill, err, flat ) ) ) / entries( M ) )
        crushed.append( ( fill < 0.3 ).mean() )
        return KINDS[ "L, crushed cells" ]( voronoi, fill, err, flat )

    r = solve( case( name, n, seed ), rules.travelled( 1, 0.5, 1e-2, norm = "want_rms" ), max_iter = 300, search_tol = 0.5, stabilizer = watch )
    for k, v in ratios.items():
        print( f"ROW { name } { n } | { k :18s} entries / those of M: max { max( v ) :.2f} mean { numpy.mean( v ) :.2f} last { v[ -1 ] :.2f}" )
    print( f"ROW { name } { n } | { r.nb_iter } matrices, converged { r.converged }, crushed cells: max { max( crushed ) :.2f} mean { numpy.mean( crushed ) :.2f}" )
