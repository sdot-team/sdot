// Recursive ( IIR ) filters along the lines of the hexagonal lattice: the fine level of a preconditioner that follows the anisotropy
// by itself.
//
// The lattice has three line directions ( u_0, u_1, u_2 at 0, 60, 120 degrees ). Along each line ( a chain of cells linked by
// faces in that direction ) the hessian restricted to the line, T = diag - alpha * ( the couplings along the line ), is
// tridiagonal; T^-1 r is a forward recursion then a backward one ( Thomas ), i.e. a two-way recursive filter whose coefficients
// come from the local weights: it spreads far where the line couples strongly, and stops where it does not. Several alphas
// ( alpha < 1: a shorter reach ) attack several frequencies at once.
//     z = 1 / ( 3 m ) sum_{direction} sum_{alpha} T_{direction,alpha}^-1 r     ( symmetric positive definite )
#pragma once

#include <vector>

namespace hexgrid {

struct HexLines {
    using T = double;
    std::vector<T> alphas = { 1.0 };
    int ndir = 3;                                  // ( directions 0 .. ndir - 1, backward k + 3: 3 on the hexagonal lattice, 2 for a square grid )
    struct Chain { std::vector<int> idx; };
    std::vector<Chain> chains;                     // all directions
    std::vector<int> chain_dir;
    // per ( chain, alpha ): Thomas factors
    std::vector<std::vector<T>> cp, inv;           // c'_i and 1 / ( d_i - a_i c'_{i-1} ), per chain x alpha
    std::vector<std::vector<T>> off;               // couplings along the chain ( i, i + 1 ), per chain
    std::vector<T> tmp;

    /// nb: n x 6 neighbours ( -1 none ), Ws: n x 6 symmetrized weights, dg: diagonal
    void build( int n, const std::vector<int> &nb, const std::vector<T> &Ws, const std::vector<T> &dg ) {
        if( chains.empty() ) {
            for( int k = 0; k < ndir; ++k ) {
                const int kb = k + 3;                  // the backward direction
                for( int i = 0; i < n; ++i ) {
                    if( nb[ 6 * i + kb ] >= 0 ) continue; // start of a chain
                    Chain c;
                    for( int j = i; j >= 0; j = nb[ 6 * j + k ] ) c.idx.push_back( j );
                    chains.push_back( c ); chain_dir.push_back( k );
                }
            }
        }
        const size_t na = alphas.size();
        off.assign( chains.size(), {} ); cp.assign( chains.size() * na, {} ); inv.assign( chains.size() * na, {} );
        for( size_t ch = 0; ch < chains.size(); ++ch ) {
            const auto &ix = chains[ ch ].idx;
            const int k = chain_dir[ ch ], m = int( ix.size() );
            off[ ch ].resize( m );
            for( int t = 0; t + 1 < m; ++t ) off[ ch ][ t ] = Ws[ 6 * size_t( ix[ t ] ) + k ];
            for( size_t a = 0; a < na; ++a ) {
                auto &c = cp[ ch * na + a ], &iv = inv[ ch * na + a ];
                c.resize( m ); iv.resize( m );
                const T al = alphas[ a ];
                T cprev = 0;
                for( int t = 0; t < m; ++t ) {
                    const T lo = t ? -al * off[ ch ][ t - 1 ] : T( 0 ), up = t + 1 < m ? -al * off[ ch ][ t ] : T( 0 );
                    const T den = dg[ ix[ t ] ] - lo * cprev;
                    iv[ t ] = den > 0 ? 1 / den : 0;
                    c[ t ] = up * iv[ t ];
                    cprev = c[ t ];
                }
            }
        }
    }
    void apply( int n, const T *r, T *z ) {
        for( int i = 0; i < n; ++i ) z[ i ] = 0;
        const size_t na = alphas.size();
        const T s = T( 1 ) / ( ndir * na );
        for( size_t ch = 0; ch < chains.size(); ++ch ) {
            const auto &ix = chains[ ch ].idx;
            const int m = int( ix.size() );
            tmp.resize( m );
            for( size_t a = 0; a < na; ++a ) {
                const auto &c = cp[ ch * na + a ], &iv = inv[ ch * na + a ];
                const T al = alphas[ a ];
                T prev = 0;
                for( int t = 0; t < m; ++t ) {        // forward: y_t = ( r_t - lo_t y_{t-1} ) / den_t
                    const T lo = t ? -al * off[ ch ][ t - 1 ] : T( 0 );
                    prev = ( r[ ix[ t ] ] - lo * prev ) * iv[ t ];
                    tmp[ t ] = prev;
                }
                for( int t = m - 2; t >= 0; --t ) tmp[ t ] -= c[ t ] * tmp[ t + 1 ]; // backward
                for( int t = 0; t < m; ++t ) z[ ix[ t ] ] += s * tmp[ t ];
            }
        }
    }
};

} // namespace hexgrid
