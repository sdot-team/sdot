#pragma once

// THE LINEAR PART OF THE 3D GRID SOLVER ( `GridNewton3D.h` ): H = dm / dpsi without a matrix, and its PCG.
//
//   operator   13 weights per cell, toward the neighbours e of positive sign ( the first non-zero coordinate > 0 ): w_e( i ) =
//              area( i, i + e ) / ( 2 |e| ), written by the geometry, zero toward a neighbour out of the grid. A face is taken from the cell
//              it leaves in a positive direction: H is symmetric by construction. The vectors are PADDED by one cell on every side ( zeros ),
//              so that the stencil never tests a bound. The faces of the cells built further than ring 1 ( rare ) go to a list ( `extras` ).
//   tents      the weighted semi-coarsened tent blurs of `GridNewton2D.h::TensorPrecond`, in D dimensions: z = r / diag + the sum over the
//              level tuples ( l_1 .. l_D ) != 0 of P D R r, R the tensor products of the 1D tents ( `Tents` ), D from the conductances along
//              each axis, weighted by their balance ( ( min / max )^pw ). The grids of all the tuples: ~ 2^D n numbers ( 8 n in 3D ).
//   pcg        zero-mean iterates ( H is singular along the constants ), the relative residual `rtol`.

#include "GridNewton2D.h"                                // Par, Tents, T
#include <array>
#include <vector>

namespace sdot {
namespace grid {

/// the 13 directions of positive sign, and the 26 offsets
struct Dirs3 {
    int e[ 13 ][ 3 ];
    Dirs3() {
        int k = 0;
        for( int ea = -1; ea <= 1; ++ea ) for( int eb = -1; eb <= 1; ++eb ) for( int ec = -1; ec <= 1; ++ec ) {
            const bool pos = ea > 0 || ( ea == 0 && ( eb > 0 || ( eb == 0 && ec > 0 ) ) );
            if( pos ) { e[ k ][ 0 ] = ea; e[ k ][ 1 ] = eb; e[ k ][ 2 ] = ec; ++k; }
        }
    }
    /// the positive direction of e ( or of -e ), -1 for 0; `flip`: e was negative
    static int index_of( int ea, int eb, int ec, bool &flip ) {
        static const Dirs3 d;
        flip = ea < 0 || ( ea == 0 && ( eb < 0 || ( eb == 0 && ec < 0 ) ) );
        if( flip ) { ea = -ea; eb = -eb; ec = -ec; }
        for( int k = 0; k < 13; ++k ) if( d.e[ k ][ 0 ] == ea && d.e[ k ][ 1 ] == eb && d.e[ k ][ 2 ] == ec ) return k;
        return -1;
    }
};

/// H, matrix-free, on padded vectors ( ( n0 + 2 ) x ( n1 + 2 ) x ( n2 + 2 ) )
struct Op3 {
    int n[ 3 ] = { 0, 0, 0 }, P1 = 0, P2 = 0;           ///< P2 = n2 + 2, P1 = ( n1 + 2 ) P2: the strides of the padded vectors
    SI PP = 0;                                           ///< their size
    NoInitVector<T> w;                                   ///< 13 x PP, w[ k PP + p ]: toward p + off[ k ]
    NoInitVector<T> dia;                                 ///< PP, the diagonal
    struct Extra { SI p, q; T w; };                      ///< ( padded indices, p < q )
    std::vector<Extra> extras;
    SI off[ 13 ];
    Par par;
    mutable NoInitVector<T> wr, wz, wp, wq;               ///< ( the vectors of `pcg3` )

    void resize( const int *nn ) {
        for( int d = 0; d < 3; ++d ) n[ d ] = nn[ d ];
        P2 = n[ 2 ] + 2; P1 = ( n[ 1 ] + 2 ) * P2; PP = SI( n[ 0 ] + 2 ) * P1;
        static const Dirs3 dirs;
        for( int k = 0; k < 13; ++k ) off[ k ] = dirs.e[ k ][ 0 ] * SI( P1 ) + dirs.e[ k ][ 1 ] * SI( P2 ) + dirs.e[ k ][ 2 ];
        // ( FIRST TOUCH BY THE THREADS THAT WILL READ: the pages of a slice of rows on the node of the thread that sweeps it -- zeroed by one
        // thread, every page of 13 PP numbers lands on one NUMA node, and the matvec of 128 threads crosses the machine )
        w.resize( 13 * PP ); dia.resize( PP );
        par.slices( n[ 0 ] + 2, 14 * PP, [&]( int a0, int a1, int ) {
            const SI p0 = SI( a0 ) * P1, p1 = SI( a1 ) * P1;
            for( int k = 0; k < 13; ++k ) std::fill( w.begin() + k * PP + p0, w.begin() + k * PP + p1, T( 0 ) );
            std::fill( dia.begin() + p0, dia.begin() + p1, T( 0 ) );
        } );
        extras.clear();
    }
    SI pad( int a, int b, int c ) const { return SI( a + 1 ) * P1 + SI( b + 1 ) * P2 + c + 1; }
    SI pad( SI i ) const { const int c = int( i % n[ 2 ] ), b = int( i / n[ 2 ] % n[ 1 ] ), a = int( i / n[ 2 ] / n[ 1 ] ); return pad( a, b, c ); }

    /// the diagonal, once the weights are written
    void finish() {
        par.slices( n[ 0 ] + 2, PP, [&]( int a0, int a1, int ) { std::fill( dia.begin() + SI( a0 ) * P1, dia.begin() + SI( a1 ) * P1, T( 0 ) ); } );
        par.slices( n[ 0 ], SI( 26 ) * PP, [&]( int a0, int a1, int ) {
            for( int a = a0; a < a1; ++a ) for( int b = 0; b < n[ 1 ]; ++b ) {
                const SI p0 = pad( a, b, 0 );
                for( int k = 0; k < 13; ++k ) {
                    const T *wk = &w[ k * PP ];
                    const SI o = off[ k ];
                    #pragma omp simd
                    for( int c = 0; c < n[ 2 ]; ++c ) dia[ p0 + c ] += wk[ p0 + c ] + wk[ p0 + c - o ];
                }
            }
        } );
        for( const Extra &e : extras ) { dia[ e.p ] += e.w; dia[ e.q ] += e.w; }
    }

    /// y = H x ( padded, the pads of x zero )
    void apply( const T *x, T *y ) const {
        par.slices( n[ 0 ], SI( 27 ) * PP, [&]( int a0, int a1, int ) {
            for( int a = a0; a < a1; ++a ) for( int b = 0; b < n[ 1 ]; ++b ) {
                const SI p0 = pad( a, b, 0 );
                #pragma omp simd
                for( int c = 0; c < n[ 2 ]; ++c ) y[ p0 + c ] = dia[ p0 + c ] * x[ p0 + c ];
                for( int k = 0; k < 13; ++k ) {
                    const T *wk = &w[ k * PP ];
                    const SI o = off[ k ];
                    #pragma omp simd
                    for( int c = 0; c < n[ 2 ]; ++c ) { const SI p = p0 + c; y[ p ] -= wk[ p ] * x[ p + o ] + wk[ p - o ] * x[ p - o ]; }
                }
            }
        } );
        for( const Extra &e : extras ) { y[ e.p ] -= e.w * x[ e.q ]; y[ e.q ] -= e.w * x[ e.p ]; }
    }

    /// the facets of `sdotplan::Laplacian` ( for the multigrid, to compare ): cell by cell, both directions
    template<class Facet>
    void facets( std::vector<Facet> &out ) const {
        out.clear();
        std::vector<std::vector<std::pair<SI,T>>> ex( size_t( n[ 0 ] ) * n[ 1 ] * n[ 2 ] );
        auto unpad = [&]( SI p ) { const int c = int( p % P2 ) - 1, b = int( p / P2 % ( n[ 1 ] + 2 ) ) - 1, a = int( p / P1 ) - 1; return ( SI( a ) * n[ 1 ] + b ) * n[ 2 ] + c; };
        for( const Extra &e : extras ) { ex[ unpad( e.p ) ].push_back( { unpad( e.q ), e.w } ); ex[ unpad( e.q ) ].push_back( { unpad( e.p ), e.w } ); }
        for( int a = 0; a < n[ 0 ]; ++a ) for( int b = 0; b < n[ 1 ]; ++b ) for( int c = 0; c < n[ 2 ]; ++c ) {
            const SI p = pad( a, b, c ), i = ( SI( a ) * n[ 1 ] + b ) * n[ 2 ] + c;
            for( int k = 0; k < 13; ++k ) {
                if( T v = w[ k * PP + p ] ) out.push_back( { i, unpad( p + off[ k ] ), double( v ) } );
                if( T v = w[ k * PP + p - off[ k ] ] ) out.push_back( { i, unpad( p - off[ k ] ), double( v ) } );
            }
            for( auto &e : ex[ i ] ) out.push_back( { i, e.first, double( e.second ) } );
        }
    }
};

/// THE TENTS IN D DIMENSIONS on dense ( unpadded ) grids: level tuples, their grids, the restriction and prolongation along an axis
template<int D>
struct TensorPrecondN {
    std::array<int,D> L{};                               ///< the coarsest level per axis
    std::array<std::vector<int>,D> sz;                   ///< sz[ d ][ l ]: the size along d at level l
    std::vector<std::array<int,D>> tup;                  ///< the tuples, the first the finest
    std::vector<NoInitVector<T>> g, Di;                  ///< per tuple: its grid, its scaling ( first touched by the threads, see `Op3::resize` )
    T c = T( 2 ) / 3, pw = T( 0.75 );
    Par par;

    int index( const std::array<int,D> &l ) const { int q = 0; for( int d = 0; d < D; ++d ) q = q * ( L[ d ] + 1 ) + l[ d ]; return q; }
    SI count( const std::array<int,D> &l ) const { SI s = 1; for( int d = 0; d < D; ++d ) s *= sz[ d ][ l[ d ] ]; return s; }

    void alloc( const int *n ) {
        for( int d = 0; d < D; ++d ) {
            sz[ d ].assign( 1, n[ d ] ); L[ d ] = 0;
            while( Tents::coarse( sz[ d ][ L[ d ] ] ) >= 2 ) { sz[ d ].push_back( Tents::coarse( sz[ d ][ L[ d ] ] ) ); ++L[ d ]; }
        }
        SI nt = 1;
        for( int d = 0; d < D; ++d ) nt *= L[ d ] + 1;
        tup.resize( nt ); g.assign( nt, {} ); Di.assign( nt, {} );
        for( SI q = 0; q < nt; ++q ) {
            std::array<int,D> l;
            SI r = q;
            for( int d = D - 1; d >= 0; --d ) { l[ d ] = int( r % ( L[ d ] + 1 ) ); r /= L[ d ] + 1; }
            tup[ q ] = l;
            const SI m = count( l );
            g[ q ].resize( m );
            if( q ) Di[ q ].resize( m );
            par.slices( int( std::min<SI>( m, 1 << 30 ) ), m, [&]( int i0, int i1, int ) {
                std::fill( g[ q ].begin() + i0, g[ q ].begin() + i1, T( 0 ) );
                if( q ) std::fill( Di[ q ].begin() + i0, Di[ q ].begin() + i1, T( 0 ) );
            } );
        }
    }

    /// along axis d, from the grid of tuple `l` to that of `l + e_d` ( restriction ) or back ( prolongation, added )
    void along( int d, const std::array<int,D> &lf, bool restrict_, const T *src, T *dst ) const {
        // lines of the fine grid along d: stride st, count of lines nl
        SI st = 1;
        for( int e = d + 1; e < D; ++e ) st *= sz[ e ][ lf[ e ] ];
        const int nf = sz[ d ][ lf[ d ] ], nc = Tents::coarse( nf );
        SI outer = 1;
        for( int e = 0; e < d; ++e ) outer *= sz[ e ][ lf[ e ] ];
        // ( a line is strided by st: gathered, done in 1D, scattered; st = 1 along the last axis )
        const SI nlines = outer * st;
        if( st == 1 ) {                                  // ( along the last axis: the lines are contiguous )
            par.slices( int( nlines ), nlines * nf, [&]( int q0, int q1, int ) {
                for( SI q = q0; q < q1; ++q ) {
                    if( restrict_ ) Tents::restrict_row( src + q * nf, nf, dst + q * nc );
                    else Tents::prolong_row_add( src + q * nc, nf, dst + q * nf );
                }
            } );
            return;
        }
        // ( another axis: whole rows of st numbers combined, as `GridNewton2D.h::TensorPrecond::restrict_a` / `prolong_a_add` )
        const SI nrows = outer * nc;
        par.slices( int( nrows ), nrows * st * 2, [&]( int q0, int q1, int ) {
            for( SI q = q0; q < q1; ++q ) {
                const SI o = q / nc;
                const int A = int( q % nc );
                if( restrict_ ) {
                    const bool h1 = 2 * A + 1 < nf, hm = A >= 1, hp = 2 * A + 2 < nf;
                    const T w0 = A == 0 ? T( 1 ) : T( 0.75 ), w1 = ! h1 ? T( 0 ) : A + 1 < nc ? T( 0.75 ) : T( 1 ), wm = hm ? T( 0.25 ) : T( 0 ), wp = hp ? T( 0.25 ) : T( 0 );
                    const T *r0 = src + ( o * nf + 2 * A ) * st, *r1 = h1 ? r0 + st : r0, *rm = hm ? r0 - st : r0, *rp = hp ? r0 + 2 * st : r0;
                    T *cr = dst + ( o * nc + A ) * st;
                    #pragma omp simd
                    for( SI b = 0; b < st; ++b ) cr[ b ] = w0 * r0[ b ] + w1 * r1[ b ] + wm * rm[ b ] + wp * rp[ b ];
                } else {
                    const T *c0 = src + ( o * nc + A ) * st, *cm = A >= 1 ? c0 - st : c0, *cp = A <= nc - 2 ? c0 + st : c0;
                    const T e0 = A == 0 ? T( 1 ) : T( 0.75 ), em = A == 0 ? T( 0 ) : T( 0.25 ), e1 = A == nc - 1 ? T( 1 ) : T( 0.75 ), ep = A == nc - 1 ? T( 0 ) : T( 0.25 );
                    T *t0 = dst + ( o * nf + 2 * A ) * st, *t1 = t0 + st;
                    #pragma omp simd
                    for( SI b = 0; b < st; ++b ) t0[ b ] += e0 * c0[ b ] + em * cm[ b ];
                    if( 2 * A + 1 < nf ) {
                        #pragma omp simd
                        for( SI b = 0; b < st; ++b ) t1[ b ] += e1 * c0[ b ] + ep * cp[ b ];
                    }
                }
            }
        } );
    }
    /// the parent of a tuple: the last axis whose level is not 0, one level less
    int parent_axis( const std::array<int,D> &l ) const { for( int d = D - 1; d >= 0; --d ) if( l[ d ] ) return d; return -1; }

    /// fill every grid from g[ 0 ] by restrictions ( tuples in increasing order: each parent comes before )
    void restrict_all() {
        for( size_t q = 1; q < tup.size(); ++q ) {
            std::array<int,D> l = tup[ q ];
            const int d = parent_axis( l );
            std::array<int,D> lp = l; --lp[ d ];
            along( d, lp, true, g[ index( lp ) ].data(), g[ q ].data() );
        }
    }
    /// add every grid back into g[ 0 ] ( decreasing order: each child before its parent )
    void prolong_all() {
        for( size_t q = tup.size() - 1; q >= 1; --q ) {
            std::array<int,D> l = tup[ q ];
            const int d = parent_axis( l );
            std::array<int,D> lp = l; --lp[ d ];
            along( d, lp, false, g[ q ].data(), g[ index( lp ) ].data() );
        }
    }

    /// the scalings, from the conductances along each axis ( `k[ d ]`: per cell, the sum of the weights of its faces times |e_d| )
    void build( const int *n, const std::array<std::vector<T>,D> &k ) {
        if( g.empty() || sz[ 0 ][ 0 ] != n[ 0 ] || ( D > 1 && sz[ 1 ][ 0 ] != n[ 1 ] ) || ( D > 2 && sz[ D - 1 ][ 0 ] != n[ D - 1 ] ) ) alloc( n );
        // E[ d ] per tuple
        std::vector<NoInitVector<T>> E( tup.size() * D );
        for( int d = 0; d < D; ++d ) {
            { const int m0 = int( g[ 0 ].size() ); par.slices( m0, m0, [&]( int i0, int i1, int ) { std::copy( k[ d ].begin() + i0, k[ d ].begin() + i1, g[ 0 ].begin() + i0 ); } ); }
            restrict_all();
            for( size_t q = 1; q < tup.size(); ++q ) {
                const T s = c / T( SI( 1 ) << tup[ q ][ d ] ) / T( SI( 1 ) << tup[ q ][ d ] );
                E[ q * D + d ].resize( g[ q ].size() );
                const int m = int( g[ q ].size() );
                T *Eq = E[ q * D + d ].data();
                const T *gq = g[ q ].data();
                par.slices( m, m, [&]( int i0, int i1, int ) { for( int i = i0; i < i1; ++i ) Eq[ i ] = s * gq[ i ]; } );
            }
        }
        for( size_t q = 1; q < tup.size(); ++q ) {
            const int m = int( g[ q ].size() );
            par.slices( m, SI( m ) * 8, [&]( int i0, int i1, int ) {
                for( int i = i0; i < i1; ++i ) {
                    T sum = 0, lo = std::numeric_limits<T>::max(), hi = 0;
                    for( int d = 0; d < D; ++d ) { const T e = E[ q * D + d ][ i ]; sum += e; lo = std::min( lo, e ); hi = std::max( hi, e ); }
                    const T x = hi > 0 ? lo / hi : T( 0 );
                    const T bal = pw == 0 ? T( 1 ) : pw == T( 0.75 ) ? std::sqrt( x ) * std::sqrt( std::sqrt( x ) ) : std::pow( x, pw );
                    Di[ q ][ i ] = sum > 0 ? bal / sum : T( 0 );
                }
            } );
        }
    }

    /// z = sum over the tuples != 0 of P D R r ( r, z dense )
    void apply_coarse( const T *r, T *z ) {
        const int m0 = int( g[ 0 ].size() );
        par.slices( m0, m0, [&]( int i0, int i1, int ) { std::copy( r + i0, r + i1, g[ 0 ].begin() + i0 ); } );
        restrict_all();
        for( size_t q = 1; q < tup.size(); ++q ) {
            T *v = g[ q ].data();
            const T *dd = Di[ q ].data();
            const int m = int( g[ q ].size() );
            par.slices( m, m, [&]( int i0, int i1, int ) {
                #pragma omp simd
                for( int i = i0; i < i1; ++i ) v[ i ] *= dd[ i ];
            } );
        }
        par.slices( m0, m0, [&]( int i0, int i1, int ) { std::fill( g[ 0 ].begin() + i0, g[ 0 ].begin() + i1, T( 0 ) ); } );
        prolong_all();
        par.slices( m0, m0, [&]( int i0, int i1, int ) { std::copy( g[ 0 ].begin() + i0, g[ 0 ].begin() + i1, z + i0 ); } );
    }
};

/// THE PCG on the padded vectors. `M( r, z )`: the preconditioner ( padded ). Returns the number of iterations
inline double pcg3_t[ 3 ] = {};                     // ( TEMPORARY: ms in the matvec, the preconditioner, the rest )
template<class Prec>
int pcg3( const Op3 &op, Prec &&M, const std::vector<T> &b, std::vector<T> &x, T rtol, int maxit ) {
    const SI PP = op.PP;
    const int *n = op.n;
    const SI nn = SI( n[ 0 ] ) * n[ 1 ] * n[ 2 ];
    // ( first touch by the threads: see `Op3::resize` )
    NoInitVector<T> &r = op.wr, &z = op.wz, &p = op.wp, &q = op.wq;   // ( the operator's: not `thread_local`, the pool's threads fill them )
    r.resize( PP ); z.resize( PP ); p.resize( PP ); q.resize( PP );
    op.par.slices( n[ 0 ] + 2, 4 * PP, [&]( int a0, int a1, int ) {
        const SI p0 = SI( a0 ) * op.P1, p1 = SI( a1 ) * op.P1;
        std::fill( r.begin() + p0, r.begin() + p1, T( 0 ) ); std::fill( z.begin() + p0, z.begin() + p1, T( 0 ) );
        std::fill( p.begin() + p0, p.begin() + p1, T( 0 ) ); std::fill( q.begin() + p0, q.begin() + p1, T( 0 ) );
        for( SI i = p0; i < p1; ++i ) r[ i ] = b[ i ];
    } );
    auto inner = [&]( auto &&f ) {                       // ( over the cells, in thread order )
        return op.par.template sum<double>( n[ 0 ], nn * 4, [&]( int a0, int a1 ) {
            double s = 0;
            for( int a = a0; a < a1; ++a ) for( int bb = 0; bb < n[ 1 ]; ++bb ) { const SI p0 = op.pad( a, bb, 0 ); for( int c = 0; c < n[ 2 ]; ++c ) s += f( p0 + c ); }
            return s;
        } );
    };
    auto center = [&]( auto &v ) {
        const double m = inner( [&]( SI i ) { return double( v[ i ] ); } ) / double( nn );
        op.par.slices( n[ 0 ], nn, [&]( int a0, int a1, int ) {
            for( int a = a0; a < a1; ++a ) for( int bb = 0; bb < n[ 1 ]; ++bb ) { const SI p0 = op.pad( a, bb, 0 ); for( int c = 0; c < n[ 2 ]; ++c ) v[ p0 + c ] -= T( m ); }
        } );
    };
    x.resize( PP );
    op.par.slices( n[ 0 ] + 2, PP, [&]( int a0, int a1, int ) { std::fill( x.begin() + SI( a0 ) * op.P1, x.begin() + SI( a1 ) * op.P1, T( 0 ) ); } );
    center( r );
    const double bb = inner( [&]( SI i ) { return double( r[ i ] ) * r[ i ]; } );
    if( ! ( bb > 0 ) ) return 0;
    M( r, z );
    center( z );
    op.par.slices( n[ 0 ] + 2, PP, [&]( int a0, int a1, int ) { std::copy( z.begin() + SI( a0 ) * op.P1, z.begin() + SI( a1 ) * op.P1, p.begin() + SI( a0 ) * op.P1 ); } );
    double rz = inner( [&]( SI i ) { return double( r[ i ] ) * z[ i ]; } );
    int it = 0;
    for( ; it < maxit; ++it ) {
        const double t0 = now_ms();
        op.apply( p.data(), q.data() );
        pcg3_t[ 0 ] += now_ms() - t0;
        const double pq = inner( [&]( SI i ) { return double( p[ i ] ) * q[ i ]; } );
        if( ! ( pq > 0 ) ) break;
        const T al = T( rz / pq );
        const double rr = op.par.template sum<double>( n[ 0 ], nn * 4, [&]( int a0, int a1 ) {
            double s = 0;
            for( int a = a0; a < a1; ++a ) for( int b2 = 0; b2 < n[ 1 ]; ++b2 ) {
                const SI p0 = op.pad( a, b2, 0 );
                for( int c = 0; c < n[ 2 ]; ++c ) { const SI i = p0 + c; x[ i ] += al * p[ i ]; r[ i ] -= al * q[ i ]; s += double( r[ i ] ) * r[ i ]; }
            }
            return s;
        } );
        if( rr <= double( rtol ) * rtol * bb ) { ++it; break; }
        const double t1 = now_ms();
        M( r, z );
        pcg3_t[ 1 ] += now_ms() - t1;
        center( z );
        const double rz2 = inner( [&]( SI i ) { return double( r[ i ] ) * z[ i ]; } );
        const T be = T( rz2 / rz );
        rz = rz2;
        op.par.slices( n[ 0 ], nn, [&]( int a0, int a1, int ) {
            for( int a = a0; a < a1; ++a ) for( int b2 = 0; b2 < n[ 1 ]; ++b2 ) { const SI p0 = op.pad( a, b2, 0 ); for( int c = 0; c < n[ 2 ]; ++c ) p[ p0 + c ] = z[ p0 + c ] + be * p[ p0 + c ]; }
        } );
    }
    center( x );
    return it;
}

/// the tents as a preconditioner of `pcg3`: r / diag + the coarse part
struct Tents3 {
    TensorPrecondN<3> tp;
    NoInitVector<T> rd, zd;

    void build( const Op3 &op ) {
        const int *n = op.n;
        const SI nn = SI( n[ 0 ] ) * n[ 1 ] * n[ 2 ];
        std::array<std::vector<T>,3> k;
        for( int d = 0; d < 3; ++d ) k[ d ].assign( nn, T( 0 ) );
        static const Dirs3 dirs;
        // ( each face counts for both its cells )
        op.par.slices( n[ 0 ], nn * 26, [&]( int a0, int a1, int ) {
            for( int a = a0; a < a1; ++a ) for( int b = 0; b < n[ 1 ]; ++b ) {
                const SI p0 = op.pad( a, b, 0 ), i0 = ( SI( a ) * n[ 1 ] + b ) * n[ 2 ];
                for( int q = 0; q < 13; ++q ) {
                    const T *wq = &op.w[ q * op.PP ];
                    const SI o = op.off[ q ];
                    for( int d = 0; d < 3; ++d ) {
                        if( ! dirs.e[ q ][ d ] ) continue;
                        T *kd = k[ d ].data() + i0;
                        #pragma omp simd
                        for( int c = 0; c < n[ 2 ]; ++c ) kd[ c ] += wq[ p0 + c ] + wq[ p0 + c - o ];
                    }
                }
            }
        } );
        tp.par = op.par;
        tp.build( n, k );
        rd.resize( nn ); zd.resize( nn );
    }
    template<class V>
    void operator()( const Op3 &op, const V &r, V &z ) {
        const int *n = op.n;
        const SI nn = SI( n[ 0 ] ) * n[ 1 ] * n[ 2 ];
        op.par.slices( n[ 0 ], nn, [&]( int a0, int a1, int ) {
            for( int a = a0; a < a1; ++a ) for( int b = 0; b < n[ 1 ]; ++b ) {
                const SI p0 = op.pad( a, b, 0 ), i0 = ( SI( a ) * n[ 1 ] + b ) * n[ 2 ];
                #pragma omp simd
                for( int c = 0; c < n[ 2 ]; ++c ) rd[ i0 + c ] = r[ p0 + c ];
            }
        } );
        tp.apply_coarse( rd.data(), zd.data() );
        op.par.slices( n[ 0 ], nn, [&]( int a0, int a1, int ) {
            for( int a = a0; a < a1; ++a ) for( int b = 0; b < n[ 1 ]; ++b ) {
                const SI p0 = op.pad( a, b, 0 ), i0 = ( SI( a ) * n[ 1 ] + b ) * n[ 2 ];
                #pragma omp simd
                for( int c = 0; c < n[ 2 ]; ++c ) z[ p0 + c ] = ( op.dia[ p0 + c ] > 0 ? r[ p0 + c ] / op.dia[ p0 + c ] : T( 0 ) ) + zd[ i0 + c ];
            }
        } );
    }
};

} // namespace grid
} // namespace sdot
