"""What is added to the matrix so that the weights do not move anyhow where the density says nothing

`stabilizer( voronoi, fill, err, flat ) -> matrix or None`: `voronoi` the laplacian of the Voronoi diagram with a uniform density, `fill` the
mass of each cell in the spread density over its target, `err` the share of the mass that is misplaced ( 1 far away, 0 at the end ),
`flat()` the laplacian of the current diagram with a uniform density."""

import numpy
import scipy.sparse as sp


def none():
    return lambda voronoi, fill, err, flat: None


def crushed( part = 1.0, under = 0.3 ):
    """the uniform laplacian around the crushed cells only, each wall by the more crushed of its two cells"""
    def add( voronoi, fill, err, flat ):
        need = numpy.clip( 1 - fill / under, 0, 1 )
        return part * voronoi.matrix( numpy.maximum( need[ voronoi.i ], need[ voronoi.j ] ) )
    return add


def uniform( part, fade = True ):
    """a constant density everywhere; `fade`: it goes away with the residual"""
    return lambda voronoi, fill, err, flat: part * ( err if fade else 1 ) * voronoi.matrix()


def uniform_here( part, fade = True ):
    """the same on the CURRENT diagram: the graph of the matrix itself, no entry more ( but nothing for a cell that has no geometry )"""
    return lambda voronoi, fill, err, flat: part * ( err if fade else 1 ) * flat().matrix()


def high_frequencies( part, fade = True ):
    """`L D^-1 L`, one order above: the uneven moves between neighbours pay, the wide ones hardly"""
    def add( voronoi, fill, err, flat ):
        L = voronoi.matrix()
        return part * ( err if fade else 1 ) * ( L @ sp.diags( 1 / voronoi.diag ) @ L )
    return add


def both( one, two ):
    def add( *args ):
        return one( *args ) + two( *args )
    return add
