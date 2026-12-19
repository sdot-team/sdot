#pragma once

// EXPERIMENT ONLY ( to be removed ): `SDOT_SPREAD_DUMP=DIR` writes each iteration of `SpreadNewton.h` to `DIR/it-K.bin`, raw doubles:
// `n, t, sigma`, then `n` values each of w ( after the raises ), d, a ( before the step ), a ( after ), fill, need, raised ( 0 / 1 ),
// then the seeds ( `2 n` ).

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace sdot {
namespace sdotplan {

inline void spread_dump( int it, double t, double sigma, const std::vector<double> &w, const std::vector<double> &d, const std::vector<double> &a,
                         const std::vector<double> &a_after, const std::vector<double> &fill, const std::vector<double> &need,
                         const std::vector<SI> &raised, const std::vector<double> &pos ) {
    const char *dir = std::getenv( "SDOT_SPREAD_DUMP" );
    if ( ! dir ) return;
    const std::string path = std::string( dir ) + "/it-" + std::to_string( it ) + ".bin";
    FILE *f = std::fopen( path.c_str(), "wb" );
    if ( ! f ) return;
    const double head[] = { double( w.size() ), t, sigma };
    std::fwrite( head, sizeof( double ), 3, f );
    for ( const auto *v : { &w, &d, &a, &a_after, &fill, &need } ) std::fwrite( v->data(), sizeof( double ), v->size(), f );
    std::vector<double> r( w.size(), 0.0 );
    for ( SI i : raised ) r[ i ] = 1;
    std::fwrite( r.data(), sizeof( double ), r.size(), f );
    std::fwrite( pos.data(), sizeof( double ), pos.size(), f );
    std::fclose( f );
}

} // namespace sdotplan
} // namespace sdot
