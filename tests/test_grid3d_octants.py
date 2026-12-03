"""THE RING-1 CELLS OF A 3D GRID BY THEIR OCTANT PIECES ( `grid/Octant3.h` ): the closed forms against the clipping ( `Cell3` ), on random
cells of every regime -- smooth crossed curvatures ( the octants that are not submodular ), noise, large linear parts ( a cell far from its
seed ), walls. The formula is verified, not proven ( see its header ): this is the verification, massive.

    errand run --env numpy 'sdot-ffi/tests/test_grid3d_octants.py::*'
"""

from errand import test

_KERNEL = r"""
auto &inputs = args.inputs; auto &outputs = args.outputs;
const SI nb = SI( inputs.options( 0 ) );
std::uint64_t state = std::uint64_t( inputs.options( 1 ) ) * 0x9E3779B97F4A7C15ull + 1;
auto rnd = [&]() { state ^= state << 13; state ^= state >> 7; state ^= state << 17; return double( state >> 11 ) * 0x1.0p-53; };   // [ 0, 1 )
auto sym = [&]() { return 2 * rnd() - 1; };
sdot::sdotplan::Cell3 cl;
double taken = 0, dvol = 0, darea = 0, fails = 0, worse = 0, viol2 = 0, pieces = 0, dpiece = 0;
for( SI t = 0; t < nb; ++t ) {
    const int regime = int( t % 4 );
    // psi on the 26 neighbours ( psi_0 = 0 ): a quadratic with crossed terms, noise, a linear part
    double A[ 3 ][ 3 ], g[ 3 ];
    const double amp = regime == 0 ? 0.05 : regime == 1 ? 0.5 : 1.0;
    for( int i = 0; i < 3; ++i ) { g[ i ] = ( regime == 3 ? 8.0 : 1.0 ) * sym(); for( int j = 0; j <= i; ++j ) A[ i ][ j ] = A[ j ][ i ] = amp * sym(); }
    const double noise = regime == 2 ? 0.3 * rnd() : 0.0;
    double H[ 27 ];
    for( int ea = -1; ea <= 1; ++ea ) for( int eb = -1; eb <= 1; ++eb ) for( int ec = -1; ec <= 1; ++ec ) {
        const int e[ 3 ] = { ea, eb, ec };
        double psi = 0;
        for( int i = 0; i < 3; ++i ) { psi += g[ i ] * e[ i ]; for( int j = 0; j < 3; ++j ) psi += 0.5 * A[ i ][ j ] * e[ i ] * e[ j ]; }
        psi += noise * sym();
        H[ sdot::grid::dir3( ea, eb, ec ) ] = ( ea | eb | ec ) == 0 ? sdot::grid::OCT_INF : 0.5 * ( ea * ea + eb * eb + ec * ec - psi );
    }
    // walls: none, or near ( a cell on the border of the box, or past it at a coarse level )
    double wlo[ 3 ], whi[ 3 ];
    for( int d = 0; d < 3; ++d ) {
        wlo[ d ] = rnd() < 0.2 ? 0.5 + 2 * rnd() : sdot::grid::OCT_INF;
        whi[ d ] = rnd() < 0.2 ? 0.5 + 2 * rnd() : sdot::grid::OCT_INF;
    }
    // ( a neighbour missing: past the box )
    for( int d = 0; d < 3; ++d ) {
        if( wlo[ d ] < 1 ) for( int k = 0; k < 27; ++k ) if( ( d == 0 ? k / 9 : d == 1 ? k / 3 % 3 : k % 3 ) == 0 ) H[ k ] = sdot::grid::OCT_INF;
        if( whi[ d ] < 1 ) for( int k = 0; k < 27; ++k ) if( ( d == 0 ? k / 9 : d == 1 ? k / 3 % 3 : k % 3 ) == 2 ) H[ k ] = sdot::grid::OCT_INF;
    }
    sdot::grid::Cell3Out o;
    const bool ok = sdot::grid::octant_cell( H, wlo, whi, o );
    int e[ 3 * 26 ], id[ 26 ], ne = 0;
    double hh[ 26 ];
    for( int k = 0; k < 27; ++k ) {
        if( k == 13 || H[ k ] >= sdot::grid::OCT_INF ) continue;
        e[ 3 * ne ] = k / 9 - 1; e[ 3 * ne + 1 ] = k / 3 % 3 - 1; e[ 3 * ne + 2 ] = k % 3 - 1; hh[ ne ] = H[ k ]; id[ ne ] = k; ++ne;
    }
    double v, area[ 27 ], wall[ 6 ];
    if( ! sdot::grid::clip_cell( cl, wlo, whi, ne, e, hh, id, v, area, 27, wall ) ) { fails += 1; continue; }
    // the piece in a random box ( the zone certificate ), against the clipping of the cell by the box
    {
        double lo[ 3 ], hi[ 3 ], wl2[ 3 ], wh2[ 3 ];
        for( int d = 0; d < 3; ++d ) { lo[ d ] = -2.5 + 3 * rnd(); hi[ d ] = lo[ d ] + 0.2 + 2.5 * rnd(); wl2[ d ] = std::min( wlo[ d ], -lo[ d ] ); wh2[ d ] = std::min( whi[ d ], hi[ d ] ); }
        double pv;
        const bool pok = sdot::grid::octant_piece( H, wlo, whi, lo, hi, pv );
        if( pok ) {
            double v2, a2[ 27 ], w2[ 6 ];
            if( wl2[ 0 ] > -wh2[ 0 ] && wl2[ 1 ] > -wh2[ 1 ] && wl2[ 2 ] > -wh2[ 2 ] && sdot::grid::clip_cell( cl, wl2, wh2, ne, e, hh, id, v2, a2, 27, w2 ) ) {
                pieces += 1;
                dpiece = std::max( dpiece, std::abs( pv - v2 ) );
            }
        }
    }
    if( ! ok ) continue;
    taken += 1;
    const double sc = std::max( 1.0, std::cbrt( std::max( v, 0.0 ) ) );
    double dv = std::abs( o.vol - v ) / ( sc * sc * sc ), da = 0;
    for( int k = 0; k < 27; ++k ) da = std::max( da, std::abs( o.area[ k ] - area[ k ] ) / ( sc * sc ) );
    for( int d = 0; d < 6; ++d ) da = std::max( da, std::abs( o.wall[ d ] - wall[ d ] ) / ( sc * sc ) );
    dvol = std::max( dvol, dv ); darea = std::max( darea, da );
    worse += dv > 1e-10 || da > 1e-10;
}
outputs.res( 0 ) = double( nb ); outputs.res( 1 ) = taken; outputs.res( 2 ) = dvol; outputs.res( 3 ) = darea; outputs.res( 4 ) = fails; outputs.res( 5 ) = worse; outputs.res( 6 ) = pieces; outputs.res( 7 ) = dpiece;
"""


def _run( nb, seed ):
    import numpy
    import loom
    import sdot                                          # ( its headers in the include path )
    from loom.compilation.FfiCode import FfiCode
    from loom.tensor import Axis, RealTensor, ShapeVar
    res = RealTensor[ Axis( ShapeVar( 8 ), name = "num_res" ) ]()
    loom.ffi_call( "sdot_test_octant3", FfiCode.inline( includes = [ "sdot/grid/Octant3.h" ], code = _KERNEL ),
                   options = RealTensor[ Axis( ShapeVar( 2 ), name = "num_opt" ) ]( numpy.array( [ nb, seed ], dtype = numpy.float64 ) ),
                   res = loom.out( res ), has_dynamic_capacity = False )
    from loom.tensor.host import to_host
    return numpy.asarray( to_host( res.value ), dtype = float )


if test( "the_octant_pieces_are_the_clipped_cell" ):
    from loom.testing import need
    need( "cpu" )
    nb, taken, dvol, darea, fails, worse, pieces, dpiece = _run( 400000, 7 )
    print( f"pieces in random boxes: { int( pieces ) } by the octants, max |dvol| { dpiece:.1e}" )
    assert dpiece < 1e-10 and pieces > 0.3 * nb, ( pieces, dpiece )
    print( f"{ int( nb ) } random cells: the formula takes { taken / nb:.1%}, max |dvol| { dvol:.1e}, max |darea| { darea:.1e}, clipping failed { int( fails ) }" )
    assert worse == 0 and dvol < 1e-10 and darea < 1e-10, ( dvol, darea, worse )
    assert taken > 0.5 * nb, taken                       # ( mixed planes and empty pieces: the rest goes to the clipping )
    assert fails < 1e-4 * nb, fails
