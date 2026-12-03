// A Fourier preconditioner for the hexagonal lattice: z = S^-1 L0^-1 S^-1 r, S = diag^1/2, L0 the constant-coefficient Neumann
// laplacian of the lattice seen as its R x Wc index grid ( offset rows ), solved by a 2D DCT-II / DCT-III ( FFTW, r2r ).
// Symbol of L0 ( up to a constant, irrelevant for CG ): ( 2 - 2 cos( pi k / Wc ) ) + ( 4 / 3 ) ( 2 - 2 cos( pi l / R ) ) ( the
// rows are sqrt( 3 ) / 2 apart: isotropic for the smooth modes ); the constant mode is dropped ( the caller keeps zero mean ).
// Exact for a uniform hessian on smooth modes, blind to the variation of the coefficients beyond the diagonal scaling.
#pragma once

#include <fftw3.h>
#include <cmath>
#include <vector>

namespace hexgrid {

struct HexFourier {
    using T = double;
    int R = 0, Wc = 0;
    T ry = T( 4 ) / 3;                             // ( the weight of the row term: 4 / 3 on the hexagonal lattice, 1 on a square grid )
    std::vector<T> is, il, buf;                    // 1 / sqrt( diag ), 1 / symbol, work
    fftw_plan fwd = nullptr, bwd = nullptr;
    ~HexFourier() { if( fwd ) { fftw_destroy_plan( fwd ); fftw_destroy_plan( bwd ); } }

    void build( int R_, int Wc_, const std::vector<T> &diag ) {
        if( R_ != R || Wc_ != Wc ) {
            if( fwd ) { fftw_destroy_plan( fwd ); fftw_destroy_plan( bwd ); }
            R = R_; Wc = Wc_;
            buf.assign( size_t( R ) * Wc, 0 );
            fwd = fftw_plan_r2r_2d( R, Wc, buf.data(), buf.data(), FFTW_REDFT10, FFTW_REDFT10, FFTW_MEASURE );
            bwd = fftw_plan_r2r_2d( R, Wc, buf.data(), buf.data(), FFTW_REDFT01, FFTW_REDFT01, FFTW_MEASURE );
            il.assign( buf.size(), 0 );
            const T norm = T( 4 ) * R * Wc;        // ( REDFT10 then REDFT01 multiplies by 2 R . 2 Wc )
            for( int l = 0; l < R; ++l )
                for( int k = 0; k < Wc; ++k ) {
                    const T s = ( 2 - 2 * std::cos( M_PI * k / Wc ) ) + ry * ( 2 - 2 * std::cos( M_PI * l / R ) );
                    il[ size_t( l ) * Wc + k ] = k || l ? 1 / ( s * norm ) : 0;
                }
        }
        is.resize( diag.size() );
        for( size_t i = 0; i < diag.size(); ++i ) is[ i ] = diag[ i ] > 0 ? 1 / std::sqrt( diag[ i ] ) : 0;
    }
    void apply( const T *r, T *z ) {
        const size_t n = buf.size();
        for( size_t i = 0; i < n; ++i ) buf[ i ] = is[ i ] * r[ i ];
        fftw_execute( fwd );
        for( size_t i = 0; i < n; ++i ) buf[ i ] *= il[ i ];
        fftw_execute( bwd );
        for( size_t i = 0; i < n; ++i ) z[ i ] = is[ i ] * buf[ i ];
    }
};

} // namespace hexgrid
