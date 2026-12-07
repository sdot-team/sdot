#pragma once

// THE CALL of `solve_bounds_1d` from loom ( `SdotPlan1dCells.py` ): flat tensors in, flat tensors out. `prm` holds
// `nb_pieces, nb_gaussians, lo, hi, partial, tol`; the tensors of the pieces and of the gaussians have at least one entry
// ( padding beyond the counts ). `stats` receives `cost, status, nb_iter, residual`. Host only.

#include "bounds_1d.h"

namespace sdot {
namespace ot1d {

inline void bounds_1d_ffi( const auto &x, const auto &m, const auto &e, const auto &L, const auto &R, const auto &c, const auto &s,
                           const auto &W, const auto &prm, auto &&w, auto &&a, auto &&b, auto &&mass, auto &&bary, auto &&gx,
                           auto &&gL, auto &&gR, auto &&gW, auto &&gc, auto &&gs, auto &&stats ) {
    const int n = int( x.shape( 0 ) ), K = int( double( prm( 0 ) ) ), G = int( double( prm( 1 ) ) );
    Density1d rho;
    if ( K > 0 ) {
        rho.e.resize( K + 1 );
        rho.L.resize( K );
        rho.R.resize( K );
        for ( int k = 0; k <= K; ++k ) rho.e[ k ] = double( e( k ) );
        for ( int k = 0; k < K; ++k ) { rho.L[ k ] = double( L( k ) ); rho.R[ k ] = double( R( k ) ); }
    }
    for ( int g = 0; g < G; ++g ) {
        rho.c.push_back( double( c( g ) ) );
        rho.s.push_back( double( s( g ) ) );
        rho.W.push_back( double( W( g ) ) );
    }
    rho.lo = double( prm( 2 ) );
    rho.hi = double( prm( 3 ) );
    rho.finish();

    std::vector<double> xv( n ), mv( n ), wv( n ), av( n ), bv( n ), mav( n ), bav( n ), gxv( n );
    std::vector<double> gLv( std::max( K, 1 ) ), gRv( std::max( K, 1 ) ), gWv( std::max( G, 1 ) ), gcv( std::max( G, 1 ) ), gsv( std::max( G, 1 ) );
    for ( int i = 0; i < n; ++i ) { xv[ i ] = double( x( i ) ); mv[ i ] = double( m( i ) ); }
    Bounds1dOut out{ wv.data(), av.data(), bv.data(), mav.data(), bav.data(), gxv.data(), gLv.data(), gRv.data(), gWv.data(), gcv.data(), gsv.data() };
    solve_bounds_1d( rho, xv.data(), mv.data(), n, double( prm( 4 ) ) != 0, double( prm( 5 ) ), out );

    for ( int i = 0; i < n; ++i ) {
        w( i ) = wv[ i ]; a( i ) = av[ i ]; b( i ) = bv[ i ]; mass( i ) = mav[ i ]; bary( i ) = bav[ i ]; gx( i ) = gxv[ i ];
    }
    for ( int k = 0; k < int( gL.shape( 0 ) ); ++k ) { gL( k ) = k < K ? gLv[ k ] : 0.0; gR( k ) = k < K ? gRv[ k ] : 0.0; }
    for ( int g = 0; g < int( gW.shape( 0 ) ); ++g ) { gW( g ) = g < G ? gWv[ g ] : 0.0; gc( g ) = g < G ? gcv[ g ] : 0.0; gs( g ) = g < G ? gsv[ g ] : 0.0; }
    stats( 0 ) = out.cost;
    stats( 1 ) = out.status;
    stats( 2 ) = out.nb_iter;
    stats( 3 ) = out.residual;
}

} // namespace ot1d
} // namespace sdot
