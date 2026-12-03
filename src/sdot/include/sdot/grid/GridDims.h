// THE SIZES OF A LEVEL OF THE GRID SOLVER ( `GridNewton2D.h` ), for its kernels
#pragma once

namespace sdot {
namespace grid {

/// `na` x `nb` seeds, seed ( a, b ) at ( a, b ) in index units, flat index a nb + b ( C order ); the box
/// [ -1/2, ha - 1/2 ] x [ -1/2, hb - 1/2 ]. On the finest level ha = na, hb = nb; a coarse level l has ceil( n / 2^l ) cells of
/// side 2^l along an axis of n, over the same box ( ha = n / 2^l ): with an odd count, the last cells overhang the box and their
/// seeds may lie outside it ( by less than 1/2 ). From an int N: the N x N grid.
struct Dims {
    int na = 0, nb = 0;
    double ha = 0, hb = 0;
    Dims() = default;
    Dims( int N ) : na( N ), nb( N ), ha( N ), hb( N ) {}
    Dims( int na, int nb ) : na( na ), nb( nb ), ha( na ), hb( nb ) {}
    Dims( int na, int nb, double ha, double hb ) : na( na ), nb( nb ), ha( ha ), hb( hb ) {}
    long long size() const { return (long long)na * nb; }
    bool operator==( const Dims &o ) const { return na == o.na && nb == o.nb && ha == o.ha && hb == o.hb; }
};

} // namespace grid
} // namespace sdot
