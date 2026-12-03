#pragma once

// ANY DENSITY FOR THE 3D GRID SOLVER ( `GridNewton3D.h` ), through sdot's cells, as `GridNewton2D.h::DistCells` in 2D: the cell of a seed is
// rebuilt from a given list of neighbours ( the ring that the certificate passed ) and the domain, then integrated by `measure_and_facets`
// ( its mass, the integral of the density on each face ) or by `integrate_moments_into` ( the outputs ). The geometry of the solver ( the
// octant pieces, the certificate ) does not depend on the density: only the masses and the weights of H come from here.

#include "GridNewton2D.h"
#include "../cell/Plane.h"
#include <atomic>
#include <chrono>

namespace sdot {
namespace grid {

/// the seeds of a 3D grid as sdot sees them ( `GridListPd` in 3D )
struct GridListPd3 {
    using TF = double;
    static constexpr int  ct_dim = 3;
    static constexpr bool on_cpu = true;
    static constexpr bool has_weights = true;

    int n[ 3 ];
    double o[ 3 ], h;                                    ///< the corner of the grid and the side of a cell ( physical, at this level )
    const T *psi;                                        ///< index units
    const int *ranks = nullptr;                          ///< the neighbours of the cell being built
    int nb = 0;

    SI   nb_seeds() const { return SI( n[ 0 ] ) * n[ 1 ] * n[ 2 ]; }
    SI   user_id( SI k ) const { return k; }
    SI   seed_of( SI k ) const { return k; }
    auto point( SI k ) const {
        const T c = T( k % n[ 2 ] ) + T( 0.5 ), b = T( k / n[ 2 ] % n[ 1 ] ) + T( 0.5 ), a = T( k / n[ 2 ] / n[ 1 ] ) + T( 0.5 );
        return Vector<TF,3>::with_func( [&]( PI d ) { return d == 0 ? o[ 0 ] + h * a : d == 1 ? o[ 1 ] + h * b : o[ 2 ] + h * c; } );
    }
    TF   weight( SI k ) const { return h * h * psi[ k ]; }

    /// the cuts of a cell: the seeds of `ranks`, in order ( `sdotplan::ProviderList` in 3D )
    template<class TK>
    struct Provider {
        const GridListPd3 &pd;
        SI k0;
        int q = 0;
        TF p0[ 3 ], w0;
        Provider( const GridListPd3 &pd, SI k0 ) : pd( pd ), k0( k0 ) {
            const auto p = pd.point( k0 );
            for( int d = 0; d < 3; ++d ) p0[ d ] = p[ d ];
            w0 = pd.weight( k0 );
        }
        template<class State>
        bool next( const State &, NothingLocal &, Plane<TK,3> &p ) {
            if( q >= pd.nb ) return false;
            const SI k = pd.ranks[ q++ ];
            const auto pj = pd.point( k );
            TF p1[ 3 ] = { pj[ 0 ], pj[ 1 ], pj[ 2 ] };
            p = bisector<TK,3>( p0, w0, p1, pd.weight( k ), int( k ) );
            return true;
        }
    };
    template<class TK>
    auto provider( SI k0 ) const { return Provider<TK>( *this, k0 ); }
};

/// ( TEMPORARY, an experiment ) the density without its integrals by the cell: by its simplices only
template<class D>
struct NoCellIntegral : D {
    NoCellIntegral( const D &d ) : D( d ) {}
    template<class... A> void integrate_cell( A &&... ) const = delete;
    template<class... A> void integrate_moments_cell( A &&... ) const = delete;
};

inline std::atomic<double> t_make_total{ 0 }, t_integ_total{ 0 }, t_mass_total{ 0 };   // ( TEMPORARY: seconds, over the threads )

/// THE CELLS OF sdot for a density `Dist` on the domain `Dom` ( the box of the grid ): one copy per thread
template<class Dom,class Dist,class TK>
struct DistCells3 {
    using Local = typename Dom::template Local<TK>;
    static constexpr int nbc = diagram::nb_work_cells<Dist>();

    const Dom &dom;
    Dist base;                                           ///< the density as given
    Dist dist;                                           ///< the one integrated: `base`, or its convolution during the width continuation
    GridListPd3 pd;
    double S;                                            ///< index units per unit of mass ( the volume of the box in index units: the masses sum to 1 )
    SI cap = 64, words = 0;
    std::vector<std::int32_t> scratch;
    bool failed = false;                                 ///< a cell that sdot could not build or integrate
    double t_make = 0, t_integ = 0, t_mass = 0;         ///< ( TEMPORARY )
    ~DistCells3() { double e = t_make_total.load(); while( ! t_make_total.compare_exchange_weak( e, e + t_make ) ); e = t_integ_total.load(); while( ! t_integ_total.compare_exchange_weak( e, e + t_integ ) ); e = t_mass_total.load(); while( ! t_mass_total.compare_exchange_weak( e, e + t_mass ) ); }

    /// THE WIDTH CONTINUATION ( a sum of gaussians: `SumOfGaussians::with_convolution` ): the density blurred by a gaussian of width `b`
    /// ( physical, 0: the density itself ), and the width below which it stops
    static constexpr bool blurrable = requires( const Dist &d ) { d.with_convolution( 0.0 ); d.smallest_sigma(); };
    void set_blur( double b ) { if constexpr ( blurrable ) dist = b > 0 ? base.with_convolution( b ) : base; }
    double smallest_sigma() const { if constexpr ( blurrable ) return double( base.smallest_sigma() ); else return 0; }

    DistCells3( const Dom &dom, const Dist &dist, const int *n, const double *o, double h, double volume ) : dom( dom ), base( dist ), dist( dist ), S( volume / ( h * h * h ) ) {
        for( int d = 0; d < 3; ++d ) { pd.n[ d ] = n[ d ]; pd.o[ d ] = o[ d ]; }
        pd.h = h; pd.psi = nullptr;
        resize();
    }
    DistCells3( const DistCells3 &that ) : dom( that.dom ), base( that.base ), dist( that.dist ), pd( that.pd ), S( that.S ), cap( that.cap ) { resize(); }
    void resize() {
        words = diagram::words_for<Local,double>( cap, nbc, false );
        scratch.assign( size_t( words ) + 16, 0 );
    }
    void bind( const T *psi ) { pd.psi = psi; }

    /// the mass of cell i ( index units ) and `face( j, c_ij )` ( c_ij = int_face rho / ( 2 |x_i - x_j| ), index units ) for each neighbour
    template<class F>
    bool cell( SI i, const int *ranks, int nb, double &mass, F &&face ) {
        pd.ranks = ranks;
        pd.nb = nb;
        for( ;; ) {
            Carver cv{ scratch.data(), words };
            Local c, piece;
            c.attach( cv, cap );
            if constexpr ( nbc > 1 ) piece.attach( cv, cap );
            else                     piece = c;
            double m = 0;
            // ( c_ij of sdot: int rho / ( 2 |p_i - p_j| ), physical; index units: S h^2 )
            // ( TEMPORARY: the time of the construction and of the integrals, cumulated over the threads )
            const auto t0 = std::chrono::steady_clock::now();
            bool ok = diagram::make_cell( pd, c, i, dom );
            const auto t1 = std::chrono::steady_clock::now();
            if( ok && std::getenv( "SDOT_GRID3_MASSONLY_T" ) ) { double mm = 0; diagram::integrate_into<double>( mm, c, piece, dist ); t_mass += std::chrono::duration<double>( std::chrono::steady_clock::now() - t1 ).count(); }
            const auto t1b = std::chrono::steady_clock::now();
            if( ok ) ok = sdotplan::measure_and_facets_of( pd, i, c, piece, dist, m, [&]( SI j, double cij ) { face( j, S * pd.h * pd.h * cij ); }, true, nullptr );
            const auto t2 = std::chrono::steady_clock::now();
            t_integ -= std::chrono::duration<double>( t1b - t1 ).count();
            t_make += std::chrono::duration<double>( t1 - t0 ).count(); t_integ += std::chrono::duration<double>( t2 - t1 ).count();
            if( ok ) { mass = S * m; return true; }
            if( cap > 8192 ) { failed = true; mass = 0; return false; }
            cap *= 2;
            resize();
        }
    }

    /// the moments of cell i: barycenter relative to the seed and the second moment about it, index units ( `S` mass )
    bool moments( SI i, const int *ranks, int nb, double &mass, double *bx, double &m2 ) {
        pd.ranks = ranks;
        pd.nb = nb;
        for( ;; ) {
            Carver cv{ scratch.data(), words };
            Local c, piece;
            c.attach( cv, cap );
            if constexpr ( nbc > 1 ) piece.attach( cv, cap );
            else                     piece = c;
            double m = 0, s2 = 0, mx[ 3 ] = { 0, 0, 0 };
            auto first = [&]( int d ) -> double & { return mx[ d ]; };
            if( diagram::make_cell( pd, c, i, dom ) && diagram::integrate_moments_into<double>( m, first, s2, c, piece, dist ) ) {
                const auto p = pd.point( i );
                const double h = pd.h;
                double pp = 0, pm = 0;
                for( int d = 0; d < 3; ++d ) { bx[ d ] = m > 0 ? ( mx[ d ] / m - p[ d ] ) / h : 0.0; pp += p[ d ] * p[ d ]; pm += p[ d ] * mx[ d ]; }
                mass = S * m;
                m2 = S * ( s2 - 2 * pm + m * pp ) / ( h * h );
                return true;
            }
            if( cap > 8192 ) return false;
            cap *= 2;
            resize();
        }
    }
};

} // namespace grid
} // namespace sdot
