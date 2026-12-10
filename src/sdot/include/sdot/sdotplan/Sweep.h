#pragma once

// =====================================================================================
// THE SOLVER'S DIAGRAMS : what Newton asks of a power diagram, and nothing else.
//
//     set_weights( w )              set the weights ( user order ); the tree's majorants become stale
//     measures( a, &fa )             ONE sweep : the measure of each cell AND its facets
//                                   `c_ij = int_{facet} rho / ( 2 |p_i - p_j| )` ( `Laplacian.h` )
//     ensure_majorants()             the majorants of the current weights, redone if they are stale
//
// THE MAJORANTS ARE REDONE LAZILY: only a weighted walk of the tree reads them ( `cell/Providers.h::ProviderBsp`, the limits of
// `Bounds.h::Bounds2D` ), and the sweeps of the rings ( `Rings2D.h`, `Rings3D.h` ) make most cells without it. A sweep that walks
// calls `ensure_majorants` first; the rings put their walks off until the end of a pass, and redo the majorants then, if any.
// Measured before ( 2026-12 ): redoing them at every `set_weights` was 8 to 19 % of the 2D diagram time.
//
// Everything runs here on the CPU queue ( `CpuQueue::run_threads` : blocks of cells dealt in turn,
// in storage order, where two consecutive seeds are neighbours in space: `diagram::for_each_seed` ). The scratch
// of the cells is MANAGED HERE, not by loom : a solver chains a hundred diagrams in a single
// call, and an overflow must only restart the sweep in progress, not the whole call. One
// row of words per thread, doubled as long as a cell does not fit.
//
// The cell of a seed is built as everywhere ( `diagram::make_cell` : the domain, then the
// planes that the storage provider proposes ), its mass integrated as everywhere
// ( `diagram::integrate_into` ), and its facets read as `diagram::hessian_row` reads them -- this
// file adds no geometry, it chains.
//
// A SINK ( partial transport, `PowerDiagram( sink_weight = ... )` ): the cell of a seed is integrated inside its ball only
// ( `diagram::cell_dist` ), and the mass beyond goes to the sink, which Newton sees as ONE MORE SEED, identifier 0 ( the user's seeds
// move to `1 .. n` ): its mass is what the cells leave of the density, its weight is the gauge ( `w_0 = 0`: the sink weight of the
// diagram ), and its facet with seed `i` is `c_is = d m_i / d r2_i` -- the sphere inside the cell. The graph stays a Laplacian ( a
// row sums to zero ), and Newton, its gauge and its linear solvers are those of the balanced transport.
//
// A NON-CONSTANT DENSITY on a facet : the distribution must know how to integrate its density on
// a facet ( `facet_mass( piece, cut )` -- 2D gaussians do it in closed form ) ; failing
// that the laplacian cannot be assembled and the compilation says so.
// =====================================================================================

#include <loom/support/kernels/CpuQueue.h>
#include "../diagram/Ops.h"
#include "../integration/SimplexRule.h"
#include "../bsp_build_level.h"
#include "../bsp_refresh_majorants.h"
#include "Laplacian.h"
#include "Groups.h"
#include "GraphGuess.h"
#include "Rings2D.h"
#include "UnweightedSeeds.h"
#include "Rings3D.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <limits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#ifdef _WIN32
    // not <windows.h>: its macros ( INFINITE, min, max ) leak into everything included after
    extern "C" {
        struct sdot_MemoryStatusEx { unsigned long length, load; unsigned long long total_phys, avail_phys, total_page, avail_page, total_virtual, avail_virtual, avail_ext; };
        __declspec( dllimport ) int __stdcall GlobalMemoryStatusEx( sdot_MemoryStatusEx * );
    }
#else
    #include <unistd.h>
#endif
#include <vector>

namespace sdot {
namespace sdotplan {

inline double now() {
    using namespace std::chrono;
    return duration<double>( steady_clock::now().time_since_epoch() ).count();
}

/// the mass of a facet for the density of a piece : `rho * measure` for a constant density, what
/// the distribution can say about it otherwise
template<class Dens,class Pc>
double density_facet_mass( const Dens &dens, const Pc &pc, int cut, double mes ) {
    if constexpr ( Dens::is_constant )
        return double( dens.value ) * mes;
    else if constexpr ( requires { dens.facet_mass( pc, cut ); } )
        return double( dens.facet_mass( pc, cut ) );
    else if constexpr ( requires { pc.template for_each_facet_simplex<double>( cut, []( const auto &, double ) {} ); } &&
                        ( requires { dens.value_at( Vector<double,Pc::ct_dim>() ); } || requires { dens.dens.value_at( Vector<double,Pc::ct_dim>() ); } ) ) {
        // ANY DIMENSION: the rule of `integration/SimplexRule.h` on the ( D - 1 )-simplices of the facet, exact for a polynomial
        // piece of known degree, of degree 5 otherwise ( a hessian, not a mass: the masses are exact elsewhere )
        constexpr int D = Pc::ct_dim;
        constexpr int degree = [] { if constexpr ( requires { Dens::degree; } ) return int( Dens::degree ); else return 5; }();
        const auto &pointwise = [&]() -> const auto & {
            if constexpr ( requires { dens.value_at( Vector<double,D>() ); } ) return dens;
            else                                                             return dens.dens;
        }();
        auto value = [&]( const auto &x ) { return double( pointwise.value_at( x ) ); };
        double res = 0;
        pc.template for_each_facet_simplex<double>( cut, [&]( const auto &p, double vol ) {
            integration::for_each_simplex_node<D-1,double>( degree, [&]( const double *bary, double w ) {
                Vector<double,D> x;
                for ( int d = 0; d < D; ++d ) {
                    x[ d ] = 0;
                    for ( int k = 0; k < D; ++k )
                        x[ d ] += bary[ k ] * p[ k ][ d ];
                }
                res += vol * w * value( x );
            } );
        } );
        return res;
    } else
        static_assert( Dens::is_constant, "sdotplan : this distribution does not know how to integrate its density on a facet ( `facet_mass` )" );
    return 0;
}

/// the MADE cell `c` of the seed of rank `k` : its mass in `mass`, and `facet( j, c_kj )` for each neighbour
/// `j` ( in ranks ). Returns `false` if the scratch was not enough.
template<class PD,class Local>
bool measure_and_facets_of( const PD &pd, SI k, Local &c, Local &piece, const auto &full_dist,
                            double &mass, auto &&facet, bool with_facets, double *to_sink ) {
    using TF = typename PD::TF;
    constexpr int D = PD::ct_dim;
    const auto &dist = diagram::cell_dist( pd, k, full_dist );
    TF m = 0;
    if ( ! diagram::integrate_into<TF>( m, c, piece, dist ) )
        return false;
    mass = double( m );
    if ( ! with_facets )
        return true;

    // the neighbours of the cell are its live cuts : one slot per cut, accumulated piece
    // by piece ( a piece carries the same identifiers, plus those of its box )
    c.tidy();
    const int nc = c.nb_cuts();
    // a cell can have MANY neighbours ( the seed off a line of 1000 collinear seeds has one facet per seed of the line ): the
    // stack covers the usual ones, the heap the others. It must NOT be reported as a scratch overflow: more room would not
    // help, and `measures` would double the scratch for ever
    double stack_vals[ 512 ];
    std::vector<double> heap_vals;
    double *vals = stack_vals;
    if ( nc > 512 ) {
        heap_vals.resize( nc );
        vals = heap_vals.data();
    }
    for ( int q = 0; q < nc; ++q )
        vals[ q ] = 0;
    PieceWorkspace<Local> ws{ piece };
    auto plane_of = [&]( int q, auto *dir, auto &off ) {
        typename PD::TF d[ D ], o;
        diagram::plane_of( pd, c, k, q, d, o );
        for ( int i = 0; i < D; ++i )
            dir[ i ] = d[ i ];
        off = o;
    };
    if constexpr ( requires { DECAYED_TYPE_OF( dist )::cuts_facets; } ) {
        // a density that cuts the FACETS of the cell itself ( `Mesh` ): what the pieces would miss -- an element on the far side of
        // a facet that lies on its side -- is not lost
        dist.for_each_facet_mass( c, plane_of, [&]( int cut, auto part ) { vals[ cut ] += double( part ); } );
        // ... and in a ball ( a sink ), what the sphere sweeps when the weight grows: read off the pieces
        if constexpr ( requires { DECAYED_TYPE_OF( dist )::in_ball; } ) {
            double sk = 0;
            dist.for_each_piece( c, ws, [&]( const auto &pc, const auto &dens ) {
                if constexpr ( requires { dens.weight_mass( pc ); } )
                    sk += double( dens.weight_mass( pc ) );
            } );
            if ( to_sink )
                *to_sink = sk;
        }
    } else {
        double sk = 0;
        dist.for_each_piece( c, ws, [&]( const auto &pc, const auto &dens ) {
            if constexpr ( requires { dens.weight_mass( pc ); } )
                sk += double( dens.weight_mass( pc ) );
            pc.template for_each_facet<TF>( [&]( int cut, TF mes ) {
                const int id = pc.cid[ cut ];
                if ( id < 0 )
                    return;                                  // the domain, or a box edge : immobile
                const double val = density_facet_mass( dens, pc, cut, double( mes ) );
                for ( int q = 0; q < nc; ++q )
                    if ( c.cid[ q ] == id ) {
                        vals[ q ] += val;
                        break;
                    }
            } );
        } );
        if ( to_sink )
            *to_sink = sk;
    }
    if ( ws.overflow )
        return false;

    auto coefficient = [&]( int q ) {                    // `c_kj` ( two members of a GROUP: the distance of their virtual diracs in
        // the frame of their lowest common aggregate, `diagram::group_distance2` -- each facet then speaks of its own weights )
        const double d2 = double( diagram::group_distance2( pd, k, c.cid[ q ] ) );
        return d2 > 0 ? vals[ q ] / ( 2 * std::sqrt( d2 ) ) : -1.0;
    };
    if constexpr ( is_periodic<PD>() ) {
        // PERIODIC: a facet with an IMAGE of the cell itself moves with no weight ( both sides carry `w_k` ), and two images of
        // the same seed are ONE neighbour of the laplacian -- their coefficients are summed into the first, under the seed's rank
        for ( int q = 0; q < nc; ++q ) {
            if ( c.cid[ q ] < 0 || pd.seed_of( c.cid[ q ] ) == k ) {
                vals[ q ] = -1;
                continue;
            }
            vals[ q ] = coefficient( q );
            if ( vals[ q ] < 0 )
                continue;
            const SI sq = pd.seed_of( c.cid[ q ] );
            for ( int r = 0; r < q; ++r )
                if ( vals[ r ] >= 0 && pd.seed_of( c.cid[ r ] ) == sq ) {
                    vals[ r ] += vals[ q ];
                    vals[ q ] = -1;                       // merged: not a facet of its own
                    break;
                }
        }
        for ( int q = 0; q < nc; ++q )
            if ( vals[ q ] >= 0 )
                facet( pd.seed_of( c.cid[ q ] ), vals[ q ] );
    } else {
        for ( int q = 0; q < nc; ++q ) {
            if ( c.cid[ q ] < 0 )
                continue;
            const double cq = coefficient( q );
            if ( cq >= 0 )
                facet( c.cid[ q ], cq );
        }
    }
    return true;
}

/// the same, the cell made first
template<class PD,class Local>
bool measure_and_facets( const PD &pd, SI k, Local &c, Local &piece, const auto &dom, const auto &full_dist,
                         double &mass, auto &&facet, bool with_facets, double *to_sink = nullptr ) {
    if ( ! diagram::make_cell( pd, c, k, dom ) )
        return false;
    return measure_and_facets_of( pd, k, c, piece, full_dist, mass, facet, with_facets, to_sink );
}

/// THE DIAGRAM AS SEEN BY NEWTON. `pd` is the storage ( `PowerDiagram_Bsp` / `_Plain` ) whose
/// weights -- and tree majorants -- are WRITABLE views ( `with_weights` ) : this is
/// where they are written.
template<class PD,class Dom,class Dist,class TK>
struct Sweep {
    using TF = typename PD::TF;
    using Local = typename Dom::template Local<TK>;
    static constexpr int D = PD::ct_dim;
    static constexpr int nbc = diagram::nb_work_cells<Dist>();
    /// a SINK: one more seed for Newton, identifier 0 ( see the head of the file ); `off` shifts the user's identifiers
    static constexpr bool sink = diagram::has_sink<PD>();
    /// a RADIAL integrand ( `PowerDiagram( radial_func = ... )` ): the masses grow with their own weight, beyond the facets
    /// ( `weight_mass`, `m_i / ( 2 eps )` ). Newton sees it as a sink: a GROUND, node 0 of weight 0, linked to each seed by that
    /// coefficient. Its target is `total_mass - sum nu = sum nu` and its mass `total_mass - sum a`, `total_mass = 2 sum nu` ( set
    /// by the caller ): its residual is `- sum_i ( a_i - nu_i )`, and the system of the seeds is `J d = nu - a` exactly
    static constexpr bool radial = diagram::has_radial<PD>();
    static constexpr bool ground = sink || radial;
    static constexpr SI   off  = ground ? 1 : 0;

    const CpuQueue &queue;
    PD             &pd;                                  ///< the weights are written there ( output views )
    const Dom      &dom;
    const Dist     *dist;                                ///< the current density ( it changes from one step to the next )
    int             nt;                                  ///< virtual threads ( blocks of cells dealt in turn )
    SI              cap;                                 ///< vertices per local cell
    SI              words = 0;
    std::vector<std::vector<std::int32_t>> scratch;      ///< one row per thread
    std::vector<std::vector<Facet>>      fa_th;        ///< the facets, per thread
    std::vector<SI> rank_of;                             ///< the rank of seed `i` ( user order; the sink first, rank 0, when there is one )
    double          total_mass = 0;                      ///< SINK: the mass of the density in the domain ( `domain_mass` ); RADIAL: `2 sum nu`
    /// GROUPS ( `Groups.h` ): Newton's unknowns are those of the tree of aggregates, and `set_weights` turns them into the
    /// diagram's outer weights and virtual weights ( which `pd` then carries as writable views, `with_groups` )
    static constexpr bool groups = has_groups<PD>();
    GroupStructure  grp;

    /// THE RINGS ( `Rings2D.h`, `SDOT_RINGS`, on by default ): the sweeps from the previous diagram's graph, when the types allow it
    static constexpr bool rings_possible = D == 2 && std::is_same_v<TK,double> && std::is_same_v<TF,double>
                                        && std::is_same_v<Local,Local2<double>>
                                        && requires( PD &p ) { p.sorted_weights; };
    /// the densities that can be one constant pixel
    static const auto &one_image( const Dist &d ) { if constexpr ( is_periodic<PD>() && requires { d.dist; d.shifts; } ) return d.dist; else return d; }
    using Dist1 = DECAYED_TYPE_OF( one_image( std::declval<const Dist &>() ) );
    static constexpr bool rings_flat = ! ground && requires( const Dist1 &d ) { requires ! Dist1::is_polynomial; d.nb_pixels( 0 ); d.ramp; d.values; };
    template<class Img> void set_images( Img &img ) const {
        if constexpr ( is_periodic<PD>() )
            img.setup( pd.nb_seeds(), int( pd.image_count() ), [&]( int t, int r, int c ) { return c == D ? double( pd.image_shift( t, r ) ) : double( pd.image_linear( t, r, c ) ); } );
    }
    Rings2D<is_periodic<PD>()> rings;
    /// ... and in 3D, from the graph alone ( `Rings3D.h` )
    static constexpr bool rings3_possible = D == 3 && std::is_same_v<TK,double> && std::is_same_v<TF,double>
                                         && std::is_same_v<Local,LocalN<double,D>>
                                         && requires( PD &p ) { p.sorted_weights; };
    static constexpr bool rings3_flat = rings3_possible && ! ground && requires( const Dist1 &d ) { requires ! Dist1::is_polynomial; d.nb_pixels( 0 ); d.ramp; d.values; };
    Rings3D<is_periodic<PD>()> rings3;
    double  reject_floor = 0;                            ///< a trial under this mass will be refused: `Rings2D::floor` ( set by Newton, 0 otherwise )
    int     rings_mode = 1;                              ///< `SDOT_RINGS`: 0 off, 1 on ( default ), 2 on and traced, 3 every sweep checked

    SI     nb_overflowed = 0;                               ///< scratch doublings, in total
    int    nb_diag    = 0;
    double t_majorant = 0, t_diag = 0;                      ///< ( `t_majorant`: `set_weights` and the refreshes of the majorants )
    /// the tree's majorants describe the current weights. The storage comes in consistent ( the `Adjoint.h` diagram, whose
    /// majorants are inputs, is never written ); `set_weights` makes them stale, `ensure_majorants` redoes them
    bool   maj_fresh  = true;
    double maj_shift  = 0;                               ///< how much the majorants were loosened by `shift_majorants` ( 0 once redone )
    bool   graph_hints = false;                          ///< `load_graph` gave the weights of the previous call

    /// `pd_in` : the storage as it comes in ( its memories, `memo_*`, are copied into those of `pd` )
    Sweep( const CpuQueue &queue, PD &pd, const auto &pd_in, const Dom &dom, const Dist &dist, SI cap0 )
        : queue( queue ), pd( pd ), dom( dom ), dist( &dist ), nt( std::max( queue.nb_workers(), 1 ) ), cap( std::max<SI>( cap0, 8 ) ) {
        const SI n = pd.nb_seeds();
        if ( const char *e = std::getenv( "SDOT_RINGS" ) ) rings_mode = std::atoi( e );
        scratch.resize( nt );
        fa_th.resize( nt );
        rank_of.resize( n + off );
        if constexpr ( ground )
            rank_of[ 0 ] = 0;
        for ( SI k = 0; k < n; ++k )
            rank_of[ off + pd.user_id( k ) ] = off + k;
        resize_scratch();
        if constexpr ( groups ) {                        // the tree, in Newton's numbering ( the sink alone, first )
            const SI m = SI( pd.group_agg_parent.shape( 0 ) );
            grp.n = n + off;
            grp.m = m;
            grp.parent.assign( n + off, -1 );
            grp.sv_init.assign( n + off, 0.0 );
            for ( SI k = 0; k < n; ++k ) {
                const SI i = off + pd.user_id( k );
                grp.parent[ i ] = pd.seed_parent( k );
                grp.sv_init[ i ] = double( pd_in.group_vweights( k ) );
            }
            grp.agg_parent.resize( m );
            grp.agg_scale.resize( m );
            grp.agg_outer.resize( m );
            grp.av_init.resize( m );
            for ( SI a = 0; a < m; ++a ) {
                grp.agg_parent[ a ] = pd.agg_parent( a );
                grp.agg_scale[ a ] = double( pd.agg_scale( a ) );
                grp.agg_outer[ a ] = double( pd.agg_outer( a ) );
                grp.av_init[ a ] = double( pd_in.group_agg_vweights( a ) );
            }
            grp.build();
        }
        if constexpr ( requires { PD::has_memo; } ) {
            if constexpr ( PD::has_memo ) {              // the memory : the previous memories, or nothing ( counts 0: no walk reads garbage )
                const SI K = SI( pd.memo_nbrs.shape( 1 ) );
                for ( SI k = 0; k < n; ++k ) {
                    int c = 0;
                    if constexpr ( DECAYED_TYPE_OF( pd_in.memo_counts )::is_valid )
                        c = int( pd_in.memo_counts( k ) );
                    pd.memo_counts( k ) = c;
                    if constexpr ( DECAYED_TYPE_OF( pd_in.memo_counts )::is_valid )
                        for ( SI q = 0; q < c && q < K; ++q )
                            pd.memo_nbrs( k, q ) = int( pd_in.memo_nbrs( k, q ) );
                }
            }
        }
    }

    /// THE GRAPH OF A PREVIOUS CALL ( `GraphGuess.h` ): its CSR and the hints of what can be skipped, the guess of the rings' first
    /// sweep -- a lone `PowerDiagram` that keeps its graph from one `measures` to the next ( `PowerDiagram_Bsp._measures_by_sweep` ).
    /// Without rings for these types, nothing
    void load_graph( const auto &off, const auto &nb, const auto &lvl, const auto &slack, const auto &wprev ) {
        if constexpr ( rings_possible )
            if ( rings_mode && rings_ready() ) { GraphGuess::load( rings, off, nb, lvl, slack, wprev, queue, nt ); graph_hints = true; }
        if constexpr ( rings3_possible )
            if ( rings_mode && rings3_ready() ) { GraphGuess::load( rings3, off, nb, lvl, slack, wprev, queue, nt ); graph_hints = true; }
    }

    /// ... or from the neighbour memory a per-cell kernel wrote ( the call after the first one, `GraphGuess::load_memo` )
    void load_graph_memo( const auto &nbrs, const auto &counts ) {
        if constexpr ( rings_possible )
            if ( rings_mode && rings_ready() )
                GraphGuess::load_memo( rings, nbrs, counts, queue, nt );
        if constexpr ( rings3_possible )
            if ( rings_mode && rings3_ready() )
                GraphGuess::load_memo( rings3, nbrs, counts, queue, nt );
    }

    /// ... and the graph of the last sweep, with its hints, written into the tensors of this call ( an empty graph when no rings ran )
    void save_graph( auto &&off, auto &&nb, auto &&lvl, auto &&slack, auto &&wprev, auto &&need ) {
        if constexpr ( rings_possible )
            if ( rings.have ) { GraphGuess::save( rings, off, nb, lvl, slack, wprev, need, queue, nt ); return; }
        if constexpr ( rings3_possible )
            if ( rings3.have ) { GraphGuess::save( rings3, off, nb, lvl, slack, wprev, need, queue, nt ); return; }
        need( 0 ) = 0;
        for ( SI i = 0; i < SI( off.shape( 0 ) ); ++i )
            off( i ) = 0;
        for ( SI i = 0; i < SI( lvl.shape( 0 ) ); ++i ) {
            lvl( i ) = 2;
            slack( i ) = 0.0f;
            wprev( i ) = 0.0;
        }
    }

    /// the seeds Newton sees: those of the diagram, and the sink
    SI n() const { return pd.nb_seeds() + off; }

    /// SINK: the mass of the density in the domain -- the domain itself integrated, once
    double domain_mass() {
        for ( ;; ) {
            Carver cv{ scratch[ 0 ].data(), words };
            Local c, piece;
            c.attach( cv, cap );
            if constexpr ( nbc > 1 ) piece.attach( cv, cap );
            else                     piece = c;
            TF m = 0;
            if ( c.load( dom ) && diagram::integrate_into<TF>( m, c, piece, *dist ) )
                return double( m );
            cap *= 2;
            grow_scratch();
            ++nb_overflowed;
        }
    }

    void resize_scratch() {
        words = diagram::words_for<Local,TF>( cap, nbc, false );
        for ( auto &s : scratch )
            s.assign( size_t( words ) + 16, 0 );
    }

    /// `resize_scratch` after a doubling of `cap` -- which has to end: a cell that fails for another reason than the room
    /// would otherwise double the scratch until the memory of the machine is gone, with nothing said ( the trace
    /// included, since it would never reach the first stage ). The limit is the machine's: half of its physical memory.
    void grow_scratch() {
        resize_scratch();
        const double bytes = double( words ) * 4.0 * double( scratch.size() );
        #ifdef _WIN32
            sdot_MemoryStatusEx status; status.length = sizeof( status );
            const double ram = GlobalMemoryStatusEx( &status ) ? double( status.total_phys ) : 0.0;
        #else
            const double ram = double( sysconf( _SC_PHYS_PAGES ) ) * double( sysconf( _SC_PAGESIZE ) );
        #endif
        if ( ram > 0 && bytes > 0.5 * ram ) {
            std::fprintf( stderr, "sdotplan: the scratch of the cells reached %.1f GiB ( %lld vertices per cell ), more than half of the "
                                  "memory of the machine, and a cell still does not fit -- giving up\n",
                          bytes / double( 1 << 30 ), ( long long ) cap );
            std::abort();
        }
    }

    /// one contiguous slice of `[ 0, n )` per thread
    static void thread_range( SI n, int t, int nt, SI &b, SI &e ) {
        b = SI( ( long long ) t * n / nt );
        e = SI( ( long long ) ( t + 1 ) * n / nt );
    }

    /// THE WEIGHTS `W` ( user order ) set on the storage, and the tree majorants rebuilt
    void set_weights( const std::vector<double> &W_all ) {
        const double t0 = now();
        const SI n = pd.nb_seeds();
        const double *W = W_all.data() + off;           // ( the sink's weight is the gauge, `0`: the diagram's own )
        std::vector<double> outer;
        if constexpr ( groups ) {                        // Newton's unknowns -> the outer weights and the virtual weights of the tree
            outer.resize( n );
            queue.run_threads( nt, [&]( int t ) {
                SI b, e;
                thread_range( n, t, nt, b, e );
                for ( SI k = b; k < e; ++k ) {
                    const SI i = off + pd.user_id( k );
                    outer[ i - off ] = grp.outer( W_all, i );
                    pd.group_vweights( k ) = TF( grp.parent[ i ] >= 0 ? grp.value( W_all, i ) : 0.0 );
                }
            } );
            for ( SI a = 0; a < grp.m; ++a )
                pd.group_agg_vweights( a ) = TF( grp.agg_parent[ a ] >= 0 ? grp.value( W_all, grp.n + a ) : 0.0 );
            W = outer.data();
        }
        if constexpr ( requires { pd.sorted_weights; } ) {
            queue.run_threads( nt, [&]( int t ) {
                SI b, e;
                thread_range( n, t, nt, b, e );
                for ( SI k = b; k < e; ++k )
                    pd.sorted_weights( k ) = TF( W[ pd.user_id( k ) ] );
            } );
        } else {
            queue.run_threads( nt, [&]( int t ) {
                SI b, e;
                thread_range( n, t, nt, b, e );
                for ( SI k = b; k < e; ++k )
                    pd.weights( k ) = TF( W[ k ] );
            } );
        }
        maj_fresh = false;
        t_majorant += now() - t0;
    }

    /// THE MAJORANTS of the tree at the current weights, if they are stale ( see the head of the file ): one node per
    /// work-item, `bsp_refresh_majorant` -- or, on a grid ( `PowerDiagram_Grid.h` ), the majorants of its implicit tree.
    /// Called outside the threads: it uses them all
    void ensure_majorants() {
        if ( maj_fresh )
            return;
        const double t0 = now();
        if constexpr ( requires { pd.sorted_weights; } ) {
            // ( the large nodes by every worker, the others in turn: `bsp_refresh_majorants.h` )
            const auto &cloud = pd.sorted_cloud();
            bsp_refresh_majorants<D>( queue, nt, cloud.positions, cloud.weights, SI( pd.tree.node_begin.shape( 0 ) ),
                                      [&]( SI m ) { return SI( pd.tree.node_begin( m ) ); }, [&]( SI m ) { return SI( pd.tree.node_end( m ) ); },
                                      [&]( SI m ) -> decltype( auto ) { return pd.tree.node_wa( m ); },
                                      [&]( SI m ) -> decltype( auto ) { return pd.tree.node_wb( m ); } );
        } else if constexpr ( requires { pd.node_majorant( SI( 0 ), pd.node_wa( SI( 0 ) ), pd.node_wb( SI( 0 ) ) ); } ) {
            const SI nb_nodes = pd.nb_nodes();
            queue.run_threads( nt, [&]( int t ) {
                SI b, e;
                thread_range( nb_nodes, t, nt, b, e );
                for ( SI m = b; m < e; ++m )
                    pd.node_majorant( m, pd.node_wa( m ), pd.node_wb( m ) );
            } );
        }
        maj_fresh = true;
        maj_shift = 0;
        t_majorant += now() - t0;
    }

    /// THE MAJORANTS SHIFTED rather than redone, for a lone `PowerDiagram` from one `measures` to the next
    /// ( `PowerDiagram_Bsp._measures_by_sweep` ). Those of `pd_in` hold for the weights of the previous call, `Wp`, which came with
    /// its graph ( `load_graph` ), and were already loosened by `acc_in`. An affine majorant `w( y ) <= a . y + b` still holds for
    /// weights that moved by at most `delta` if `b` grows by `delta`: exact, O( nodes ) where a refresh is O( n ), and what the
    /// walks of the few cells without a guess ( empty before ) need. The shifts add up; past a quarter of the squared spacing of the
    /// seeds, the next walk redoes the majorants ( `ensure_majorants`, then 0 ). Without the weights of the previous call ( no graph,
    /// or one from the neighbour memory ), the majorants are redone here. After this, `pd`'s majorants hold for the current weights,
    /// loosened by `maj_shift`
    void shift_majorants( const auto &pd_in, double acc_in ) {
        if constexpr ( requires { pd.sorted_weights; } ) {
            const SI n = pd.nb_seeds(), nb_nodes = SI( pd.tree.node_begin.shape( 0 ) );
            const double *wp = nullptr;
            if constexpr ( rings_possible ) if ( graph_hints && rings.have && SI( rings.Wp.size() ) == n ) wp = rings.Wp.data();
            if constexpr ( rings3_possible ) if ( graph_hints && rings3.have && SI( rings3.Wp.size() ) == n ) wp = rings3.Wp.data();
            if ( wp == nullptr || ! ( acc_in >= 0 ) ) { ensure_majorants(); return; }
            const double t0 = now();
            std::vector<double> dm( nt, 0.0 );
            queue.run_threads( nt, [&]( int t ) {
                SI b, e; thread_range( n, t, nt, b, e );
                double m = 0;
                for ( SI k = b; k < e; ++k ) { const double d = std::fabs( double( pd.weight( k ) ) - wp[ k ] ); m = d > m || d != d ? d : m; }
                dm[ t ] = m;
            } );
            double delta = 0;
            for ( double m : dm ) delta = m > delta || m != m ? m : delta;
            if ( ! ( delta <= 1e300 ) ) { ensure_majorants(); return; }
            double vol = 1;                                  // ( the root's box: the spacing of the seeds )
            for ( int d = 0; d < D; ++d ) vol *= double( pd_in.tree.node_box( 0, 1, d ) ) - double( pd_in.tree.node_box( 0, 0, d ) );
            const double h2 = std::pow( vol / double( std::max<SI>( n, 1 ) ), 2.0 / D );
            queue.run_threads( nt, [&]( int t ) {
                SI b, e; thread_range( nb_nodes, t, nt, b, e );
                for ( SI m = b; m < e; ++m ) {
                    for ( int d = 0; d < D; ++d ) pd.tree.node_wa( m, d ) = pd_in.tree.node_wa( m, d );
                    pd.tree.node_wb( m ) = TF( double( pd_in.tree.node_wb( m ) ) + delta );
                }
            } );
            maj_shift = acc_in + delta;
            maj_fresh = maj_shift <= 0.25 * h2;
            t_majorant += now() - t0;
        } else
            ensure_majorants();
    }

    /// RINGS: a bounded domain of few edges; a density that is one constant pixel over it is `flat` -- checked at every sweep ( the
    /// density moves with the stages )
    bool rings_ready() {
        if constexpr ( rings_possible ) {
            Carver cv{ scratch[ 0 ].data(), words };
            Local c;
            c.attach( cv, cap );
            if ( ! c.load( dom ) || c.unbounded || c.nb < 3 || c.nb > decltype( rings )::DM )
                return false;
            const SI n = pd.nb_seeds();
            if ( rings.n != n || ! rings.same_domain( c.vx, c.vy, c.cid, c.nb ) ) {
                double ar = 0;                           // ( a domain in direct order, not flat )
                for ( int e = 0; e < c.nb; ++e ) { const int f = e + 1 == c.nb ? 0 : e + 1; ar += c.vx[ e ] * c.vy[ f ] - c.vy[ e ] * c.vx[ f ]; }
                if ( ! ( ar > 0 ) )
                    return false;
                rings.setup( n, nt, c.vx, c.vy, c.cid, c.nb );
                rings.clear_cells( queue );
                set_images( rings.img );
                if constexpr ( groups ) for ( SI k = 0; k < n; ++k ) rings.forced[ k ] = pd.seed_parent( k ) >= 0;
                queue.run_threads( nt, [&]( int t ) {
                    SI b, e; thread_range( n, t, nt, b, e );
                    for ( SI k = b; k < e; ++k ) { const auto p = pd.point( k ); rings.X[ k ] = double( p[ 0 ] ); rings.Y[ k ] = double( p[ 1 ] ); }
                } );
            }
            rings.flat = false;
            rings.rho = 1;
            rings.rho_max = std::numeric_limits<double>::infinity();
            if constexpr ( rings_flat ) {
                const auto &im = one_image( *dist );     // ( one pixel -- and its images -- over the whole start cell )
                if ( im.nb_pixels( 0 ) == 1 && im.nb_pixels( 1 ) == 1 && im.ramp == 0 ) {
                    const double r = double( im.values( 0, 0 ) ), full = r * rings.area_of_domain();
                    if ( r > 0 && std::fabs( domain_mass() - full ) <= 1e-13 * full ) { rings.flat = true; rings.rho = rings.rho_max = r; }
                }
            }
            rings.trace = rings_mode;
            // ( a cell too large has too much mass: true of a density that is nowhere negative -- a polynomial may be -- and without sink )
            rings.floor = reject_floor;
            if constexpr ( ground ) rings.floor = 0;
            if constexpr ( requires { requires Dist::is_polynomial; } ) rings.floor = 0;
            return true;
        } else
            return false;
    }
    bool equal_weights = false;                          ///< of the diagram ( `set_weights` )
    /// the cell of `k`; with equal weights, the tree without majorants ( the same planes, the same cell )
    bool make_cell( Local &c, SI k ) {
        if constexpr ( requires { pd.tree; pd.template provider<TK>( SI( 0 ) ); } ) {
            constexpr bool canonical = [] { if constexpr ( requires { Local::canonical; } ) return bool( Local::canonical ); else return false; }();
            if constexpr ( ! canonical )
                if ( equal_weights ) {
                    if ( ! c.load( dom ) ) return false;
                    const UnweightedSeeds<PD> un{ pd };
                    auto f = un.template provider<TK>( k );
                    return run<true>( c, f ) != CutStatus::NO_ROOM;
                }
        }
        return diagram::make_cell( pd, c, k, dom );
    }
    void look_at_weights() {
        const SI n = pd.nb_seeds();
        equal_weights = n > 0;
        const double w0 = n ? double( pd.weight( 0 ) ) : 0;
        for ( SI k = 1; k < n && equal_weights; ++k ) equal_weights = double( pd.weight( k ) ) == w0;
    }
    std::vector<double> rings_sk;                        ///< GROUND: the facet of each cell with it
    void measures_by_rings( std::vector<double> &a_all, std::vector<Facet> *fa ) {
        look_at_weights();
        double *a = a_all.data() + off;
        const SI n = pd.nb_seeds();
        const SI o = std::min( SI( rings.lvl.size() ), n );   // ( uninitialized arrays: the new tail zeroed here, by the threads )
        rings.W.resize( n ); rings.lvl.resize( n ); rings.slack.resize( n );
        if constexpr ( ground ) rings_sk.assign( n, 0.0 );
        queue.run_threads( nt, [&]( int t ) {
            SI b, e; thread_range( n, t, nt, b, e );
            for ( SI k = b; k < e; ++k ) rings.W[ k ] = double( pd.weight( k ) );
            for ( SI k = std::max( b, o ); k < e; ++k ) { rings.lvl[ k ] = 0; rings.slack[ k ] = 0; }
        } );
        struct alignas( 256 ) Work { Local c, piece; };  // ( one cache line each: the cells are written all the time )
        std::vector<Work> wk( nt );
        for ( ;; ) {
            for ( int t = 0; t < nt; ++t ) {
                Carver cv{ scratch[ t ].data(), words };
                wk[ t ].c.attach( cv, cap );
                if constexpr ( nbc > 1 ) wk[ t ].piece.attach( cv, cap );
                else                     wk[ t ].piece = wk[ t ].c;
            }
            // the cell by the walk, or the polygon `vx, vy, cid` of the rings: the masses and the facets by the same code
            auto exact = [&]( int t, SI k, double &mass, auto &&facet, auto &&polygon, const double *vx = nullptr, const double *vy = nullptr, const int *cid = nullptr, int nv = 0 ) {
                Local &c = wk[ t ].c;
                if ( vx ) {
                    if ( nv > c.cap ) return false;
                    c.nb = nv; c.unbounded = false; c.has_planes = false;
                    for ( int e = 0; e < nv; ++e ) { c.vx[ e ] = vx[ e ]; c.vy[ e ] = vy[ e ]; c.cid[ e ] = cid[ e ]; }
                } else if ( ! make_cell( c, k ) )
                    return false;
                if constexpr ( ! std::is_same_v<DECAYED_TYPE_OF( polygon ),std::nullptr_t> )
                    polygon( c.vx, c.vy, c.cid, c.nb );
                double sk = 0;
                constexpr bool fc = ! std::is_same_v<DECAYED_TYPE_OF( facet ),MassOnly>;   // ( `MassOnly`: the mass of a zone of the rings, no cell, no facet )
                if ( ! measure_and_facets_of( pd, k, c, wk[ t ].piece, *dist, mass, facet, fc, ground ? &sk : nullptr ) )
                    return false;
                if constexpr ( ground && fc ) rings_sk[ k ] = sk;
                return true;
            };
            rings.walk_ready = maj_fresh;                // ( the walks wait for the majorants, redone once if a cell needs the tree )
            if ( rings.sweep( queue, exact, [&]( int t, auto &&f ) { diagram::for_each_seed<PD>( n, t, nt, f ); }, [&] { ensure_majorants(); } ) )
                break;
            cap *= 2;
            grow_scratch();
            ++nb_overflowed;
        }
        if ( rings.rejected ) fa = nullptr;
        // one facet per neighbouring seed, the sum of its images; not the cell's own; nothing where the density is zero
        auto rows = [&]( SI k, auto &&f ) {
            if constexpr ( is_periodic<PD>() ) {
                struct E { SI s; double c; };
                thread_local std::vector<E> l;
                l.clear();
                rings.facets( k, [&]( int id, double c ) {
                    const SI s = rings.seed_of( id );
                    if ( s == k ) return;
                    for ( auto &e : l ) if ( e.s == s ) { e.c += c; return; }
                    l.push_back( { s, c } );
                } );
                for ( auto &e : l ) if ( e.c != 0 ) f( e.s, e.c );
            } else
                rings.facets( k, [&]( int id, double c ) { if ( c != 0 ) f( SI( id ), c ); } );
        };
        std::vector<SI> sums( nt + 1, 0 );
        queue.run_threads( nt, [&]( int t ) {
            SI b, e; thread_range( n, t, nt, b, e );
            SI c = 0;
            for ( SI k = b; k < e; ++k ) { a[ pd.user_id( k ) ] = rings.A[ k ]; if ( fa ) rows( k, [&]( SI, double ) { ++c; } ); }
            sums[ t + 1 ] = c;
        } );
        for ( int t = 0; t < nt; ++t ) sums[ t + 1 ] += sums[ t ];
        if ( fa ) {
            fa->resize( sums[ nt ] );
            queue.run_threads( nt, [&]( int t ) {
                SI b, e; thread_range( n, t, nt, b, e );
                SI o = sums[ t ];
                for ( SI k = b; k < e; ++k ) { const SI i = off + pd.user_id( k ); rows( k, [&]( SI s, double c ) { ( *fa )[ o++ ] = Facet{ i, off + pd.user_id( s ), c }; } ); }
            } );
        }
        if constexpr ( ground ) {                        // ( as `measures` )
            double s = 0;
            for ( SI k = 0; k < n; ++k ) {
                s += a[ pd.user_id( k ) ];
                if ( fa && rings_sk[ k ] > 0 ) { const SI i = pd.user_id( k ); fa->push_back( Facet{ off + i, 0, rings_sk[ k ] } ); fa->push_back( Facet{ 0, off + i, rings_sk[ k ] } ); }
            }
            a_all[ 0 ] = total_mass - s;
        }
        rings.store( queue );
    }

    /// 3D: the rings ( `Rings3D.h` )
    bool rings3_ready() {
        if constexpr ( rings3_possible ) {
            while ( cap < Cell3::VM ) { cap *= 2; grow_scratch(); }
            Carver cv{ scratch[ 0 ].data(), words };
            Local c;
            c.attach( cv, cap );
            const SI n = pd.nb_seeds();
            auto pos = [&]( SI i, double *p ) { const auto q = pd.point( i ); for ( int d = 0; d < 3; ++d ) p[ d ] = double( q[ d ] ); };
            if ( ! c.load( dom ) ) return false;
            const bool fresh = ! rings3.ready;
            if ( ! rings3.setup( c, n, nt, pos ) ) return false;
            rings3.clear_cells( queue );
            if ( rings3.img.n == 0 ) set_images( rings3.img );
            if ( fresh || ! rings3.zones_ready )
                if constexpr ( groups ) for ( SI k = 0; k < n; ++k ) rings3.forced[ k ] = pd.seed_parent( k ) >= 0;
            rings3.flat = false;
            rings3.rho = 1;
            rings3.rho_max = std::numeric_limits<double>::infinity();
            if constexpr ( rings3_flat ) {
                const auto &im = one_image( *dist );
                if ( im.nb_pixels( 0 ) == 1 && im.nb_pixels( 1 ) == 1 && im.nb_pixels( 2 ) == 1 && im.ramp == 0 ) {
                    const double r = double( im.values( 0, 0, 0 ) ), full = r * rings3.volume_of_domain();
                    if ( r > 0 && std::fabs( domain_mass() - full ) <= 1e-13 * full ) { rings3.flat = true; rings3.rho = rings3.rho_max = r; }
                }
            }
            rings3.trace = rings_mode;
            rings3.floor = reject_floor;
            if constexpr ( ground ) rings3.floor = 0;
            if constexpr ( requires { requires Dist::is_polynomial; } ) rings3.floor = 0;
            return true;
        } else
            return false;
    }
    void measures_by_rings3( std::vector<double> &a_all, std::vector<Facet> *fa ) {
        look_at_weights();
        double *a = a_all.data() + off;
        const SI n = pd.nb_seeds();
        struct alignas( 256 ) Work { Local c, piece; };
        std::vector<Work> wk( nt );
        {
            const SI o = std::min( SI( rings3.lvl.size() ), n );   // ( uninitialized arrays: the new tail zeroed here, by the threads )
            rings3.lvl.resize( n ); rings3.slack.resize( n );
            queue.run_threads( nt, [&]( int t ) {
                SI b, e; thread_range( n, t, nt, b, e );
                for ( SI k = std::max( b, o ); k < e; ++k ) { rings3.lvl[ k ] = 0; rings3.slack[ k ] = 0; }
            } );
        }
        if constexpr ( ground ) rings_sk.assign( n, 0.0 );
        for ( ;; ) {
            for ( int t = 0; t < nt; ++t ) {
                Carver cv{ scratch[ t ].data(), words };
                wk[ t ].c.attach( cv, cap );
                if constexpr ( nbc > 1 ) wk[ t ].piece.attach( cv, cap );
                else                     wk[ t ].piece = wk[ t ].c;
            }
            // the cell by the walk, or `given`: the masses and the facets by the same code. `edge( id )`: the cuts of a walked cell
            auto exact = [&]( int t, SI k, double &mass, auto &&facet, auto &&edge, const Cell3 *given ) {
                Local &c = wk[ t ].c;
                if ( given ) {
                    const Cell3 &g = *given;
                    const auto p = pd.point( k );
                    int to[ Cell3::PM ], nc = 0;
                    for ( int q = 0; q < g.np; ++q ) to[ q ] = -1;
                    for ( int v = 0; v < g.nv; ++v ) for ( int r = 0; r < 3; ++r ) to[ g.t[ v ][ r ] ] = 0;
                    for ( int q = 0; q < g.np; ++q ) if ( to[ q ] == 0 ) { to[ q ] = nc; c.cid[ nc++ ] = g.id[ q ] >= 0 ? g.id[ q ] : rings3.wall_ids[ -1 - g.id[ q ] ]; }
                    for ( int v = 0; v < g.nv; ++v ) {
                        c.v[ 0 ][ v ] = g.x[ v ] + double( p[ 0 ] ); c.v[ 1 ][ v ] = g.y[ v ] + double( p[ 1 ] ); c.v[ 2 ][ v ] = g.z[ v ] + double( p[ 2 ] );
                        int o[ 3 ] = { 0, 1, 2 };        // ( the cuts of a vertex are sorted )
                        auto by = [&]( int x, int y ) { if ( to[ g.t[ v ][ o[ x ] ] ] > to[ g.t[ v ][ o[ y ] ] ] ) std::swap( o[ x ], o[ y ] ); };
                        by( 0, 1 ); by( 1, 2 ); by( 0, 1 );
                        for ( int r = 0; r < 3; ++r ) { c.vk[ r ][ v ] = to[ g.t[ v ][ o[ r ] ] ]; c.vn[ r ][ v ] = g.across( v, o[ r ] ); }
                    }
                    c.nv = g.nv; c.nc = nc; c.unbounded = false; c.has_planes = false;
                } else {
                    if ( ! make_cell( c, k ) )
                        return false;
                    c.tidy();
                    if ( c.nv ) for ( int q = 0; q < c.nc; ++q ) if ( c.cid[ q ] >= 0 ) edge( c.cid[ q ] );
                    if constexpr ( requires { PD::has_memo; } )
                        if constexpr ( PD::has_memo )
                            diagram::memorize( c, k, pd.memo_nbrs, pd.memo_counts );
                }
                double sk = 0;
                constexpr bool fc = ! std::is_same_v<DECAYED_TYPE_OF( facet ),MassOnly>;   // ( `MassOnly`: the mass of a zone of the rings, no cell, no facet )
                if ( ! measure_and_facets_of( pd, k, c, wk[ t ].piece, *dist, mass, facet, fc, ground ? &sk : nullptr ) )
                    return false;
                if constexpr ( ground && fc ) rings_sk[ k ] = sk;
                return true;
            };
            rings3.walk_ready = maj_fresh;
            if ( rings3.sweep( queue, pd, exact, [&]( int t, auto &&f ) { diagram::for_each_seed<PD>( n, t, nt, f ); }, [&] { ensure_majorants(); } ) )
                break;
            cap *= 2;
            grow_scratch();
            ++nb_overflowed;
        }
        if ( rings3.rejected ) fa = nullptr;
        std::vector<SI> sums( nt + 1, 0 );
        queue.run_threads( nt, [&]( int t ) {
            SI b, e, c = 0; thread_range( n, t, nt, b, e );
            for ( SI k = b; k < e; ++k ) { a[ pd.user_id( k ) ] = rings3.A[ k ]; if ( fa ) rings3.rows( k, [&]( SI, double v ) { c += v != 0; } ); }
            sums[ t + 1 ] = c;
        } );
        for ( int t = 0; t < nt; ++t ) sums[ t + 1 ] += sums[ t ];
        if ( fa ) {
            fa->resize( sums[ nt ] );
            queue.run_threads( nt, [&]( int t ) {
                SI b, e; thread_range( n, t, nt, b, e );
                SI o = sums[ t ];
                for ( SI k = b; k < e; ++k ) { const SI i = off + pd.user_id( k ); rings3.rows( k, [&]( SI s, double v ) { if ( v != 0 ) ( *fa )[ o++ ] = Facet{ i, off + pd.user_id( s ), v }; } ); }
            } );
        }
        if constexpr ( ground ) {
            double s = 0;
            for ( SI k = 0; k < n; ++k ) {
                s += a[ pd.user_id( k ) ];
                if ( fa && rings_sk[ k ] > 0 ) { const SI i = pd.user_id( k ); fa->push_back( Facet{ off + i, 0, rings_sk[ k ] } ); fa->push_back( Facet{ 0, off + i, rings_sk[ k ] } ); }
            }
            a_all[ 0 ] = total_mass - s;
        }
        rings3.store( queue, pd );
    }

    /// `SDOT_RINGS=3`: the same diagram by the usual walk, every mass and facet compared ( one line per sweep )
    void rings_check( const std::vector<double> &a_all, const std::vector<Facet> &fa ) {
        const int mode = rings_mode;
        const bool rejected = D == 3 ? rings3.rejected : rings.rejected;
        const double fl = D == 3 ? rings3.floor : rings.floor;
        std::vector<double> b;
        std::vector<Facet> fb, fc = fa;
        rings_mode = 0;
        const double td = t_diag;
        measures( b, &fb );
        rings_mode = mode; t_diag = td; --nb_diag;
        double mean = 0, dm = 0, dc = 0, cmax = 0;
        for ( double v : b ) mean += std::fabs( v ) / double( b.size() );
        long long list = 0, only_a = 0, only_b = 0;
        size_t wi = 0, wp = 0, wq = 0;                   // ( the worst ones )
        for ( size_t i = 0; i < b.size(); ++i )
            if ( rejected ) {
                if ( ( a_all[ i ] < fl ) == ( b[ i ] < fl ) ) continue;
                if ( ++list <= 4 ) std::fprintf( stderr, "RINGSLIST cell %lld: usual %.17g rings %.17g floor %.17g mean %.3e | level %d\n", ( long long ) i, b[ i ], a_all[ i ], fl, mean, D == 2 && i >= size_t( off ) && rings.lvl.size() > size_t( rank_of[ i ] - off ) ? int( rings.lvl[ rank_of[ i ] - off ] ) : -1 );
            }
            else if ( std::fabs( a_all[ i ] - b[ i ] ) > dm ) { dm = std::fabs( a_all[ i ] - b[ i ] ); wi = i; }
        if ( ! rejected ) {
            auto lt = []( const Facet &u, const Facet &v ) { return u.i != v.i ? u.i < v.i : u.j < v.j; };
            std::sort( fb.begin(), fb.end(), lt ); std::sort( fc.begin(), fc.end(), lt );
            for ( auto &f : fb ) cmax = std::max( cmax, f.c );
            size_t p = 0, q = 0;
            while ( p < fc.size() || q < fb.size() ) {
                if ( q == fb.size() || ( p < fc.size() && lt( fc[ p ], fb[ q ] ) ) )      { only_a += fc[ p ].c > 1e-9 * cmax; dc = std::max( dc, fc[ p ].c ); ++p; }
                else if ( p == fc.size() || lt( fb[ q ], fc[ p ] ) )                        { only_b += fb[ q ].c > 1e-9 * cmax; dc = std::max( dc, fb[ q ].c ); ++q; }
                else { if ( std::fabs( fc[ p ].c - fb[ q ].c ) > dc ) { dc = std::fabs( fc[ p ].c - fb[ q ].c ); wp = p; wq = q; } ++p; ++q; }
            }
        }
        if ( ! rejected && dc > 1e-9 * cmax && fb.size() ) {  // is the usual value itself the same from both sides ?
            double back = -1, backr = -1;
            for ( auto &f : fb ) if ( f.i == fb[ wq ].j && f.j == fb[ wq ].i ) back = f.c;
            for ( auto &f : fc ) if ( f.i == fc[ wp ].j && f.j == fc[ wp ].i ) backr = f.c;
            std::fprintf( stderr, "RINGSWORST facet %lld %lld usual %.17g ( from the other side %.17g ) rings %.17g ( %.17g )\n", ( long long ) fb[ wq ].i, ( long long ) fb[ wq ].j, fb[ wq ].c, back, fc[ wp ].c, backr );
        }
        if constexpr ( D == 3 ) if ( ! rejected && dm > 1e-8 * mean && wi >= size_t( off ) ) {
            const SI k = rank_of[ wi ] - off; const auto x = pd.point( k );
            double near = 1e300; SI who = -1;
            for ( SI j = 0; j < pd.nb_seeds(); ++j ) if ( j != k ) { const auto y = pd.point( j ); double q = 0; for ( int d = 0; d < 3; ++d ) q += ( double( x[ d ] ) - double( y[ d ] ) ) * ( double( x[ d ] ) - double( y[ d ] ) ); if ( q < near ) { near = q; who = j; } }
            std::fprintf( stderr, "RINGSWORST3 cell %lld ( level %d forced %d ) usual %.6e rings %.6e mean %.3e | nearest at %.3e, usual %.6e rings %.6e, weights %.17g %.17g\n", ( long long ) wi, int( rings3.lvlp.size() > size_t( k ) ? rings3.lvlp[ k ] : -1 ), int( rings3.forced[ k ] ), b[ wi ], a_all[ wi ], mean,
                          std::sqrt( near ), b[ off + pd.user_id( who ) ], a_all[ off + pd.user_id( who ) ], double( pd.weight( k ) ), double( pd.weight( who ) ) );
        }
        if ( ! rejected && dc > 1e-9 * cmax && fb.size() ) {  // the same total per row ( twins: which of the two carries a facet is not determined ), and what the usual path itself gives from the two sides
            std::vector<double> ra( a_all.size() ), rb( a_all.size() );
            for ( auto &f : fc ) ra[ f.i ] += f.c;
            for ( auto &f : fb ) rb[ f.i ] += f.c;
            double dr = 0, asa = 0, asb = 0;
            for ( size_t i = 0; i < ra.size(); ++i ) dr = std::max( dr, std::fabs( ra[ i ] - rb[ i ] ) );
            auto asym = [&]( const std::vector<Facet> &v ) { double r = 0;
                auto lt = []( const Facet &u, const Facet &w ) { return u.i != w.i ? u.i < w.i : u.j < w.j; };
                for ( auto &f : v ) { Facet g = f; std::swap( g.i, g.j ); auto it = std::lower_bound( v.begin(), v.end(), g, lt ); r = std::max( r, it != v.end() && it->i == g.i && it->j == g.j ? std::fabs( it->c - f.c ) : f.c ); }
                return r; };
            asa = asym( fc ); asb = asym( fb );
            std::fprintf( stderr, "RINGSROWS max d row sum / cmax %.1e | asymmetry / cmax: usual %.1e rings %.1e\n", dr / cmax, asb / cmax, asa / cmax );
        }
        if constexpr ( D == 2 && std::is_same_v<Local,Local2<double>> ) if ( ! rejected && dm > 1e-10 * mean && wi >= size_t( off ) ) {   // the usual cell from each of its vertices
            const SI k = rank_of[ wi ] - off;
            Carver cv{ scratch[ 0 ].data(), words };
            Local c, piece; c.attach( cv, cap );
            if constexpr ( nbc > 1 ) piece.attach( cv, cap ); else piece = c;
            double lo = 1e300, hi = -1e300; int nv = 1;
            for ( int s = 0; s < nv; ++s ) {
                if ( ! diagram::make_cell( pd, c, k, dom ) ) break;
                nv = c.nb;
                std::vector<double> x( c.vx, c.vx + nv ), y( c.vy, c.vy + nv ); std::vector<int> id( c.cid, c.cid + nv );
                for ( int e = 0; e < nv; ++e ) { const int g = ( e + s ) % nv; c.vx[ e ] = x[ g ]; c.vy[ e ] = y[ g ]; c.cid[ e ] = id[ g ]; }
                double m = 0; const auto &dd = diagram::cell_dist( pd, k, *dist );
                if ( ! diagram::integrate_into<TF>( m, c, piece, dd ) ) break;
                lo = std::min( lo, m ); hi = std::max( hi, m );
            }
            std::fprintf( stderr, "RINGSWORST cell %lld: usual %.17g rings %.17g diff / mean %.1e | the usual cell, rotated: spread / mean %.1e\n", ( long long ) wi, b[ wi ], a_all[ wi ], dm / mean, ( hi - lo ) / mean );
        }
        std::fprintf( stderr, "RINGSCHECK n %lld | rejected %d, floor list differs %lld | max dm / mean %.1e | max dc / cmax %.1e, facets missing %lld extra %lld | cmax %.3e nb %lld %lld\n", ( long long ) pd.nb_seeds(), int( rejected ),
                      list, dm / mean, cmax > 0 ? dc / cmax : 0, only_b, only_a, cmax, ( long long ) fb.size(), ( long long ) fc.size() );
    }

    /// THE MEASURES `a` ( user order ) at the current weights, and if `fa` is not null the facets
    /// `c_ij` ( user identifiers ). One sweep, restarted on scratch overflow.
    void measures( std::vector<double> &a_all, std::vector<Facet> *fa = nullptr ) {
        const double t0 = now();
        const SI n = pd.nb_seeds();
        a_all.resize( n + off );
        double *a = a_all.data() + off;
        if constexpr ( rings_possible ) {
            if ( rings_mode && rings_ready() ) {
                measures_by_rings( a_all, fa );
                t_diag += now() - t0;
                ++nb_diag;
                if ( rings_mode >= 3 && fa )
                    rings_check( a_all, *fa );
                return;
            }
        }
        if constexpr ( rings3_possible ) {
            if ( rings_mode && rings3_ready() ) {
                measures_by_rings3( a_all, fa );
                t_diag += now() - t0;
                ++nb_diag;
                if ( rings_mode >= 3 && fa )
                    rings_check( a_all, *fa );
                return;
            }
        }
        ensure_majorants();                              // ( every cell by the walk )
        for ( ;; ) {
            std::atomic<bool> overflowed{ false };
            queue.run_threads( nt, [&]( int t ) {
                Carver cv{ scratch[ t ].data(), words };
                Local c, piece;
                c.attach( cv, cap );
                if constexpr ( nbc > 1 ) piece.attach( cv, cap );
                else                     piece = c;
                auto &fv = fa_th[ t ];
                fv.clear();
                diagram::for_each_seed<PD>( n, t, nt, [&]( SI k ) {
                    const SI i = pd.user_id( k );
                    double cs = 0;
                    if ( ! measure_and_facets( pd, k, c, piece, dom, *dist, a[ i ],
                                               [&]( SI j, double cij ) { fv.push_back( Facet{ off + i, off + pd.user_id( j ), cij } ); },
                                               fa != nullptr, ground ? &cs : nullptr ) ) {
                        overflowed = true;
                        return false;
                    }
                    if ( ground && fa != nullptr && cs > 0 ) {   // the facet with the sink ( the ground ), seen from both sides
                        fv.push_back( Facet{ off + i, 0, cs } );
                        fv.push_back( Facet{ 0, off + i, cs } );
                    }
                    // the memory ( 3D ) : the neighbours of this cell, proposed first to the next sweep --
                    // even from a rejected trial, a memory stays exact ( it only orders the cuts )
                    if constexpr ( requires { PD::has_memo; } ) {
                        if constexpr ( PD::has_memo )
                            diagram::memorize( c, k, pd.memo_nbrs, pd.memo_counts );
                    }
                    return true;
                } );
            } );
            if ( ! overflowed )
                break;
            cap *= 2;
            grow_scratch();
            ++nb_overflowed;
        }
        if ( fa ) {
            fa->clear();
            for ( auto &v : fa_th )
                fa->insert( fa->end(), v.begin(), v.end() );
        }
        if constexpr ( ground ) {                        // the sink takes what the cells leave ( the ground: see `radial` )
            double s = 0;
            for ( SI i = 0; i < n; ++i ) s += a[ i ];
            a_all[ 0 ] = total_mass - s;
        }
        t_diag += now() - t0;
        ++nb_diag;
    }

    /// THE MOMENTS at the current weights : the BARYCENTER of each cell ( its seed if it is empty )
    /// and the transport cost `sum_i int_{cell_i} |x - p_i|^2 rho`, already reduced.
    ///
    /// One more sweep, on the SAME scratch and the same per-thread split as `measures` -- this is
    /// what spares the caller from rebuilding a diagram from Python to obtain a cost
    /// ( `integrate_moments_into` returns `int rho`, `int x rho` and `int |x|^2 rho`, in absolute
    /// coordinates, and the cost of a cell follows in one line ).
    ///
    /// THE MASS DOES NOT COME OUT OF IT, and this is deliberate : for a density that is not constant per
    /// piece, `integrate_moments_into` uses quadrature where `integrate_into` has a closed form ( the
    /// exact reduction of `SumOfGaussians` ) -- measured 7e-4 relative gap on a gaussian. The
    /// mass of a cell is the one Newton measured ( `newton.a` ), not this one.
    void moments( std::vector<double> &bary, double &cost ) {
        ensure_majorants();                              // ( and the majorants the solver returns are those of its weights )
        const double t0 = now();
        const SI n = pd.nb_seeds();
        std::vector<double> mass( n, 0.0 );
        bary.assign( size_t( n ) * D, 0.0 );
        std::vector<double> cost_th( nt, 0.0 );
        for ( ;; ) {
            std::atomic<bool> overflowed{ false };
            queue.run_threads( nt, [&]( int t ) {
                Carver cv{ scratch[ t ].data(), words };
                Local c, piece;
                c.attach( cv, cap );
                if constexpr ( nbc > 1 ) piece.attach( cv, cap );
                else                     piece = c;
                double acc = 0;
                diagram::for_each_seed<PD>( n, t, nt, [&]( SI k ) {
                    const SI i = pd.user_id( k );
                    if ( ! diagram::make_cell( pd, c, k, dom ) ) {
                        overflowed = true;
                        return false;
                    }
                    TF m = 0, m2 = 0;
                    TF mx[ D ];
                    auto first = [&]( int d ) -> TF & { return mx[ d ]; };
                    if ( ! diagram::integrate_moments_into<TF>( m, first, m2, c, piece, diagram::cell_dist( pd, k, *dist ) ) ) {
                        overflowed = true;
                        return false;
                    }
                    const auto p = pd.point( k );
                    double pp = 0, px = 0;
                    for ( int d = 0; d < D; ++d ) {
                        pp += double( p[ d ] ) * double( p[ d ] );
                        px += double( p[ d ] ) * double( mx[ d ] );
                    }
                    mass[ i ] = double( m );
                    acc += double( m2 ) - 2 * px + double( m ) * pp;
                    // an empty cell keeps its seed as barycenter -- there is nothing else to say,
                    // and dividing by zero downstream would be worse
                    for ( int d = 0; d < D; ++d )
                        bary[ size_t( i ) * D + d ] = double( m ) > 0 ? double( mx[ d ] ) / double( m ) : double( p[ d ] );
                    return true;
                } );
                cost_th[ t ] = acc;
            } );
            if ( ! overflowed )
                break;
            cap *= 2;
            grow_scratch();
            ++nb_overflowed;
        }
        cost = 0;
        for ( double v : cost_th )
            cost += v;
        t_diag += now() - t0;
        ++nb_diag;
    }
};

} // namespace sdotplan
} // namespace sdot
