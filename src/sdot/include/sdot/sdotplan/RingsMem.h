// EXPERIMENT ( `SDOT_RINGS_MEM=1` ): what the rings hold, per family of arrays, in MB of capacity, and the resident memory of the process
#pragma once

#include <cstdio>
#include <cstdlib>
#include <sys/resource.h>
#include <unistd.h>

namespace sdot {
namespace sdotplan {

struct RingsMem {
    static bool on() { static const bool b = [] { const char *e = std::getenv( "SDOT_RINGS_MEM" ); return e && std::atoi( e ); }(); return b; }
    template<class V> static double mb( const V &v ) { return double( v.capacity() ) * sizeof( typename V::value_type ) / 1048576.0; }
    /// resident now ( Linux ), and the peak of the process, MB
    static double rss() {
        long pages = 0, res = 0;
        if ( FILE *f = std::fopen( "/proc/self/statm", "r" ) ) { if ( std::fscanf( f, "%ld %ld", &pages, &res ) != 2 ) res = 0; std::fclose( f ); }
        return double( res ) * double( sysconf( _SC_PAGESIZE ) ) / 1048576.0;
    }
    static double peak() {
        rusage u; getrusage( RUSAGE_SELF, &u );
#ifdef __APPLE__
        return double( u.ru_maxrss ) / 1048576.0;
#else
        return double( u.ru_maxrss ) / 1024.0;
#endif
    }
};

} // namespace sdotplan
} // namespace sdot
