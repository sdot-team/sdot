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
#include "../bsp_build_level.h"
#include "Laplacian.h"
#include "Groups.h"
#include "Rings2D.h"
#include "Voronoi.h"
#include "Morton.h"
#include <sched.h>
#include "SeedTree.h"
#include "Guess.h"
#include "Kinetic.h"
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
    else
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
    /// ... and in dimension 3 and more, from its topology ( `Kinetic.h` )
    static constexpr bool kinetic_possible = D >= 3 && std::is_same_v<TK,double> && std::is_same_v<TF,double>
                                          && std::is_same_v<Local,LocalN<double,D>>
                                          && requires( PD &p ) { p.sorted_weights; };
    Kinetic<D,is_periodic<PD>()> kin;
    int kinetic_mode = 0;                                ///< ( `SDOT_KINETIC=1`: NOT a proof, facets only; off by default, the walk is exact )
    /// in 3D, from the graph alone ( `Rings3D.h` )
    static constexpr bool rings3_possible = kinetic_possible && D == 3;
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

    /// `pd_in` : the storage as it comes in ( its memories, `memo_*`, are copied into those of `pd` )
    Sweep( const CpuQueue &queue, PD &pd, const auto &pd_in, const Dom &dom, const Dist &dist, SI cap0 )
        : queue( queue ), pd( pd ), dom( dom ), dist( &dist ), nt( std::max( queue.nb_workers(), 1 ) ), cap( std::max<SI>( cap0, 8 ) ) {
        const SI n = pd.nb_seeds();
        if ( const char *e = std::getenv( "SDOT_RINGS" ) ) rings_mode = std::atoi( e );
        if ( const char *e = std::getenv( "SDOT_KINETIC" ) ) kinetic_mode = std::atoi( e );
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
            if constexpr ( PD::has_memo ) {              // the memory : the previous memories, or nothing
                const SI K = SI( pd.memo_nbrs.shape( 1 ) );
                for ( SI k = 0; k < n; ++k ) {
                    const int c = int( pd_in.memo_counts( k ) );
                    pd.memo_counts( k ) = c;
                    for ( SI q = 0; q < c && q < K; ++q )
                        pd.memo_nbrs( k, q ) = int( pd_in.memo_nbrs( k, q ) );
                }
            }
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
            const SI nb_nodes = SI( pd.tree.node_begin.shape( 0 ) );
            queue.run_threads( nt, [&]( int t ) {
                SI b, e;
                thread_range( nb_nodes, t, nt, b, e );
                for ( SI m = b; m < e; ++m )
                    bsp_refresh_majorant( pd.sorted_cloud(), pd.tree.node_begin( m ), pd.tree.node_end( m ), pd.tree.node_wa( m ), pd.tree.node_wb( m ) );
            } );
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
        t_majorant += now() - t0;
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
    /// ( a probe, `SDOT_RINGS_VORPROBE`, `Voronoi.h` ): equal weights, every cell of the diagram by each method: times, planes proposed, cells compared
    static constexpr bool voronoi_possible = rings_possible && ! is_periodic<PD>() && requires { std::declval<PD>().tree; };
    void voronoi_probe() {
        if constexpr ( voronoi_possible ) {
            const SI n = pd.nb_seeds();
            const char *pe = std::getenv( "SDOT_RINGS_VORPER" );
            const double per = pe ? std::atof( pe ) : 2;
            double t_grid = 1e30;
            SeedGrid grid;
            for ( int r = 0; r < 3; ++r ) { const double t0 = now(); grid.build( pd, per ); t_grid = std::min( t_grid, now() - t0 ); }
            const UnweightedSeeds<PD> un{ pd };
            struct Ref { std::vector<double> area; std::vector<SI> off; std::vector<int> ids; };
            std::vector<double> area( n ), area0( n );
            std::vector<long long> key( n ), key0( n );
            std::vector<int> cnt( n ), cnt0( n );
            struct alignas( 256 ) Work { Local c; long long planes; bool bad; };
            std::vector<Work> wk( nt );
            for ( int t = 0; t < nt; ++t ) { Carver cv{ scratch[ t ].data(), words }; wk[ t ].c.attach( cv, cap ); }
            auto loop_once = [&]( auto &&make, bool counting ) {
                const double t0 = now();
                queue.run_threads( nt, [&]( int t ) {
                    wk[ t ].planes = 0; wk[ t ].bad = false;
                    Local &c = wk[ t ].c;
                    double sum = 0;
                    diagram::for_each_seed<PD>( n, t, nt, [&]( SI k ) {
                        if ( ! make( t, k, c ) ) { wk[ t ].bad = true; return false; }
                        if ( counting ) {
                            double a = 0;
                            long long h = 0;
                            for ( int e = 0; e < c.nb; ++e ) {
                                const int f = e + 1 == c.nb ? 0 : e + 1;
                                const double l = std::fabs( c.vx[ f ] - c.vx[ e ] ) + std::fabs( c.vy[ f ] - c.vy[ e ] );
                                a += ( c.vx[ e ] - c.vx[ 0 ] ) * ( c.vy[ f ] - c.vy[ 0 ] ) - ( c.vy[ e ] - c.vy[ 0 ] ) * ( c.vx[ f ] - c.vx[ 0 ] );
                                if ( l > 1e-9 / std::sqrt( double( n ) ) ) h += ( long long )( ( unsigned long long )( c.cid[ e ] + 100 ) * 0x9E3779B97F4A7C15ull >> 8 );
                            }
                            area[ k ] = a / 2; key[ k ] = h; cnt[ k ] = c.nb;
                        } else
                            sum += c.nb ? c.vx[ 0 ] : 0;
                        return true;
                    } );
                    if ( sum == 0.123456789 ) std::fprintf( stderr, "." );
                } );
                return now() - t0;
            };
            // a cell out of room ( `NO_ROOM` ): the room doubled and the whole loop again, as `measures` does -- not a failure
            auto loop = [&]( auto &&make, bool counting ) {
                while ( true ) {
                    const double t = loop_once( make, counting );
                    bool bad = false;
                    for ( auto &w : wk ) bad |= w.bad;
                    if ( ! bad ) return t;
                    cap *= 2;
                    grow_scratch();
                    ++nb_overflowed;
                    for ( int i = 0; i < nt; ++i ) { Carver cv{ scratch[ i ].data(), words }; wk[ i ].c.attach( cv, cap ); }
                }
            };
            auto method = [&]( const char *name, auto &&fast, auto &&slow, bool ref ) {
                double best = 1e30;
                for ( int r = 0; r < 5; ++r ) best = std::min( best, loop( fast, false ) );
                loop( slow, true );
                long long np = 0; bool bad = false;
                for ( auto &w : wk ) { np += w.planes; bad |= w.bad; }
                double nbv = 0; for ( SI k = 0; k < n; ++k ) nbv += cnt[ k ];
                if ( ref ) { area0 = area; key0 = key; cnt0 = cnt; }
                double da = 0, s = 0; long long dk = 0;
                for ( SI k = 0; k < n; ++k ) { da = std::max( da, std::fabs( area[ k ] - area0[ k ] ) ); s += area[ k ]; dk += key[ k ] != key0[ k ]; }
                std::fprintf( stderr, "VOR %-9s n %lld nt %d per %.1f | ns/cell %.1f ( x threads %.1f ) planes %.2f nv %.2f | da x n %.1e other neighbours %lld area sum - 1 %.1e bad %d\n", name,
                              ( long long ) n, nt, per, best * 1e9 / double( n ), best * 1e9 * nt / double( n ), double( np ) / double( n ), nbv / double( n ), da * double( n ), dk, s - 1, int( bad ) );
            };
            auto by = [&]( auto &&prov ) { return [&, prov]( int, SI k, Local &c ) { if ( ! c.load( dom ) ) return false; auto f = prov( k ); return run<true>( c, f ) != CutStatus::NO_ROOM; }; };
            auto count = [&]( auto &&prov ) { return [&, prov]( int t, SI k, Local &c ) { if ( ! c.load( dom ) ) return false; CountPlanes<DECAYED_TYPE_OF( prov( k ) )> f{ prov( k ), wk[ t ].planes }; return run<true>( c, f ) != CutStatus::NO_ROOM; }; };
            auto unit = [&]( int, SI k, Local &c ) { return diagram::make_cell( pd, c, k, dom ); };
            auto w = [&]( SI k ) { return pd.template provider<TK>( k ); };
            auto a = [&]( SI k ) { return un.template provider<TK>( k ); };
            auto b = [&]( SI k ) { const auto p = pd.point( k ); return ProviderSeedGrid<TK>( grid, k, double( p[ 0 ] ), double( p[ 1 ] ) ); };
            const bool build_only = std::getenv( "SDOT_RINGS_VORBUILDONLY" ) != nullptr;   // ( measures of the Morton build alone )
            if ( ! build_only ) method( "unit", unit, count( w ), true );
            if ( ! std::getenv( "SDOT_RINGS_VORONLY" ) ) method( "weighted", by( w ), count( w ), false );
            if ( ! build_only ) method( "A tree", by( a ), count( a ), false );
            if ( const char *me = std::getenv( "SDOT_RINGS_VORMORTON" ) ) {    // ( `Morton.h`: sort + radix tree, built from the seeds in a shuffled order )
                constexpr int DM = PD::ct_dim;
                std::vector<int> perm( n );
                for ( SI k = 0; k < n; ++k ) perm[ k ] = int( k );
                { uint64_t s = 12345; for ( SI k = n - 1; k > 0; --k ) { s = s * 6364136223846793005ull + 1442695040888963407ull; std::swap( perm[ k ], perm[ ( s >> 33 ) % uint64_t( k + 1 ) ] ); } }
                std::vector<double> X[ DM ];
                const double *xp[ DM ];
                for ( int d = 0; d < DM; ++d ) { X[ d ].resize( n ); xp[ d ] = X[ d ].data(); }
                for ( SI i = 0; i < n; ++i ) { const auto p = pd.point( perm[ i ] ); for ( int d = 0; d < DM; ++d ) X[ d ][ i ] = double( p[ d ] ); }
                auto runner = [&]( int T, auto &&job ) { queue.run_threads( T, job ); };
                for ( const char *c = me; *c; ) {
                    const int leaf = std::atoi( c );
                    while ( *c && *c != ',' ) ++c;
                    if ( *c ) ++c;
                    MortonTree<TK,DM> mt; mt.leaf = leaf;
                    double tb = 1e30, tk = 0, ts = 0, tt = 0;
                    const char *sm = std::getenv( "SDOT_RINGS_VORSORT" );
                    for ( const char *c2 = sm ? sm : "1"; *c2; ) {   // ( the sort variants, timed; the last one is kept for the cells )
                        const int mode = std::atoi( c2 );
                        while ( *c2 && *c2 != ',' ) ++c2;
                        if ( *c2 ) ++c2;
                        tb = 1e30; int passes = 0;
                        for ( int r = 0; r < 5; ++r ) { MortonTree<TK,DM> m2; m2.leaf = leaf; m2.sort_mode = mode; const double t0 = now(); m2.build( runner, now, nt, int( n ), xp ); const double t = now() - t0; if ( t < tb ) { tb = t; tk = m2.t_keys; ts = m2.t_sort; tt = m2.t_tree; passes = m2.passes; } }
                        std::fprintf( stderr, "MORTON sort mode %d n %lld nt %d | ns/seed %.1f ( keys %.1f sort %.1f tree %.1f ) shared passes %d\n", mode, ( long long ) n, nt, tb * 1e9 / double( n ), tk * 1e9 / double( n ), ts * 1e9 / double( n ), tt * 1e9 / double( n ), passes );
                        mt.sort_mode = mode;
                    }
                    if ( build_only ) continue;
                    mt.build( runner, now, nt, int( n ), xp );
                    UninitBuf<int> ids, where; ids.resize( n ); where.resize( n );
                    queue.run_threads( nt, [&]( int t ) { for ( SI q = n * t / nt; q < n * ( t + 1 ) / nt; ++q ) { ids[ q ] = perm[ mt.rank[ q ] ]; where[ ids[ q ] ] = int( q ); } } );
                    long long nl = 0, sl = 0; for ( const auto &nd : mt.nodes ) if ( nd.right < 0 ) { ++nl; sl += nd.end - nd.beg; }
                    std::fprintf( stderr, "MORTON build leaf %d n %lld nt %d | ns/seed %.1f ( keys %.1f sort %.1f tree %.1f ) | nodes %zu leaves %lld avg %.2f depth %d | B/seed %.1f\n", leaf, ( long long ) n, nt,
                                  tb * 1e9 / double( n ), tk * 1e9 / double( n ), ts * 1e9 / double( n ), tt * 1e9 / double( n ), mt.nodes.size(), nl, double( sl ) / double( std::max( nl, 1LL ) ), mt.depth, double( mt.bytes() ) / double( n ) );
                    char name[ 32 ];
                    auto mv = [&]<int V>( const char *tag ) {
                        auto fast = [&]( SI q ) { return ProviderMorton<TK,DM,V>( mt, ids.data(), int( q ) ); };
                        auto slow = [&]( SI k ) { return ProviderMorton<TK,DM,V>( mt, ids.data(), where[ k ] ); };
                        std::snprintf( name, sizeof( name ), "M%s %d", tag, leaf );
                        method( name, by( fast ), count( slow ), false );
                    };
                    mv.template operator()<0>( "" );
                    if ( std::getenv( "SDOT_RINGS_VORSQUARE" ) ) mv.template operator()<1>( "sq" );
                    if ( std::getenv( "SDOT_RINGS_VORSCALE" ) ) {   // ( where the threads lose: how the cells are dealt, and cells kept in cache )
                        static const char *mode_names[] = { "blocks 256 interleaved", "contiguous slices", "dynamic chunks 4096", "cache-resident 2048 per thread" };
                        for ( int mode = 0; mode < 4; ++mode ) {
                            double best = 1e30;
                            for ( int r = 0; r < 5; ++r ) {
                                std::atomic<SI> next{ 0 };
                                const double t0 = now();
                                queue.run_threads( nt, [&]( int t ) {
                                    Local &c = wk[ t ].c;
                                    double sum = 0;
                                    auto one = [&]( SI q ) { c.load( dom ); ProviderMorton<TK,DM,0> f( mt, ids.data(), int( q ) ); run<true>( c, f ); sum += c.nb; };
                                    if ( mode == 0 ) diagram::for_each_seed<PD>( n, t, nt, [&]( SI q ) { one( q ); return true; } );
                                    else if ( mode == 1 ) { for ( SI q = n * t / nt; q < n * ( t + 1 ) / nt; ++q ) one( q ); }
                                    else if ( mode == 2 ) { for ( SI b; ( b = next.fetch_add( 4096 ) ) < n; ) for ( SI q = b; q < std::min<SI>( n, b + 4096 ); ++q ) one( q ); }
                                    else { const SI b = n * t / nt, tot = n * ( t + 1 ) / nt - b, m = std::min<SI>( 2048, tot ); for ( SI i = 0; i < tot; ++i ) one( b + i % m ); }
                                    if ( sum == 0.5 ) std::fprintf( stderr, "." );
                                } );
                                best = std::min( best, now() - t0 );
                            }
                            std::fprintf( stderr, "SCALE leaf %d n %lld nt %d %-32s ns/cell %.1f ( x threads %.1f )\n", leaf, ( long long ) n, nt, mode_names[ mode ], best * 1e9 / double( n ), best * 1e9 * nt / double( n ) );
                        }
                        // per thread: the time of its contiguous slice, then a pure ALU loop ( the speed of its core under full load )
                        std::vector<double> tt( nt ), ta( nt );
                        std::vector<int> cpu( nt );
                        queue.run_threads( nt, [&]( int t ) {
                            Local &c = wk[ t ].c;
                            double sum = 0;
                            const double t0 = now();
                            for ( SI q = n * t / nt; q < n * ( t + 1 ) / nt; ++q ) { c.load( dom ); ProviderMorton<TK,DM,0> f( mt, ids.data(), int( q ) ); run<true>( c, f ); sum += c.nb; }
                            tt[ t ] = now() - t0;
                            if ( sum == 0.5 ) std::fprintf( stderr, "." );
                            #ifdef __linux__
                            cpu[ t ] = sched_getcpu();
                            #else
                            cpu[ t ] = -1;
                            #endif
                        } );
                        queue.run_threads( nt, [&]( int t ) {
                            const double t0 = now();
                            uint64_t x = uint64_t( t ) + 1;
                            for ( int i = 0; i < 100000000; ++i ) x = x * 6364136223846793005ull + 1442695040888963407ull;
                            ta[ t ] = now() - t0;
                            if ( x == 7 ) std::fprintf( stderr, "." );
                        } );
                        auto stats = [&]( const char *what, std::vector<double> v ) {
                            std::vector<int> o( nt ); for ( int t = 0; t < nt; ++t ) o[ t ] = t;
                            std::sort( o.begin(), o.end(), [&]( int a, int b ) { return v[ a ] < v[ b ]; } );
                            std::fprintf( stderr, "THREADS n %lld nt %d %-6s ms min %.1f med %.1f max %.1f | slowest ( thread@cpu ms ):", ( long long ) n, nt, what, v[ o[ 0 ] ] * 1e3, v[ o[ nt / 2 ] ] * 1e3, v[ o[ nt - 1 ] ] * 1e3 );
                            for ( int i = nt - 1; i >= std::max( 0, nt - 6 ); --i ) std::fprintf( stderr, " %d@%d %.1f", o[ i ], cpu[ o[ i ] ], v[ o[ i ] ] * 1e3 );
                            std::fprintf( stderr, " | fastest: %d@%d\n", o[ 0 ], cpu[ o[ 0 ] ] );
                        };
                        stats( "cells", tt ); stats( "alu", ta );
                    }
                }
            }
            if ( std::getenv( "SDOT_RINGS_VORONLY" ) ) return;
            if ( std::getenv( "SDOT_RINGS_VORWALK" ) ) {    // ( measures: where the time of A goes )
                {
                    std::vector<int> roff( n + 1, 0 ), rids;
                    Local &c = wk[ 0 ].c;
                    for ( SI k = 0; k < n; ++k ) { c.load( dom ); RecordPlanes<DECAYED_TYPE_OF( a( k ) )> f{ a( k ), rids }; run<true>( c, f ); roff[ k + 1 ] = int( rids.size() ); }
                    auto r = [&]( SI k ) { const auto q = pd.point( k ); return ProviderFinalOnly<PD,TK>{ pd, rids.data() + roff[ k ], rids.data() + roff[ k + 1 ], { double( q[ 0 ] ), double( q[ 1 ] ) } }; };
                    method( "replay A", by( r ), count( r ), false );
                }
                CompactTree<TK,PD::ct_dim> ctree;
                { const double t0 = now(); ctree.build( pd.tree, SI( pd.tree.node_begin.shape( 0 ) ) ); std::fprintf( stderr, "WALK compact copy %.1f ns/seed, %.1f B/seed\n", ( now() - t0 ) * 1e9 / double( n ), double( ctree.box.size() * sizeof( TK ) + ctree.be.size() * 4 ) / double( n ) ); }
                const double ghz = [&] { const double t0 = now(); const auto c0 = vor_tsc(); for ( int i = 0; i < 20000000; ++i ) __asm__ volatile( "" ); return double( vor_tsc() - c0 ) / ( now() - t0 ) * 1e-9; }();
                auto wv = [&]<int V>( const char *name ) {
                    for ( auto &x : walk_stat ) x = 0;
                    for ( auto &x : walk_cyc ) x = 0;
                    auto f = [&]( SI k ) { return WalkProbe<PD,TK,V>( pd, &ctree, k ); };
                    method( name, by( f ), count( f ), false );
                    const double nc = double( walk_stat[ 0 ] );
                    std::fprintf( stderr, "WALK %-10s per cell: pops %.1f, box tests %.1f, refused %.1f, leaves %.2f, seeds %.1f", name, walk_stat[ 1 ] / nc, walk_stat[ 2 ] / nc, walk_stat[ 3 ] / nc, walk_stat[ 4 ] / nc, walk_stat[ 5 ] / nc );
                    if ( V & 1 ) std::fprintf( stderr, " | ns: box tests %.1f, ordering %.1f, next %.1f", walk_cyc[ 0 ] / ghz / nc, walk_cyc[ 1 ] / ghz / nc, walk_cyc[ 2 ] / ghz / nc );
                    std::fprintf( stderr, "\n" );
                };
                wv.template operator()<0>( "walk" ); wv.template operator()<8>( "leaf simd" ); wv.template operator()<10>( "leaf compact" );
            }
            if ( ! std::getenv( "SDOT_RINGS_VORNOGRID" ) ) {
                auto stats = [&]( const char *name ) { std::fprintf( stderr, "VORSTAT %-9s rings past 1 %.3f, refused seeds %.2f, see %.2f per cell\n", name, double( vor_stat[ 1 ] ) / double( vor_stat[ 0 ] ), double( vor_stat[ 2 ] ) / double( vor_stat[ 0 ] ), double( vor_stat[ 3 ] ) / double( vor_stat[ 0 ] ) ); for ( auto &x : vor_stat ) x = 0; };
                for ( auto &x : vor_stat ) x = 0;
                method( "B grid", by( b ), count( b ), false ); stats( "B grid" );
                SeedGrid gm; gm.morton = true; gm.build( pd, per );
                bool use_m = false;
                auto bv = [&]<int V>( const char *name ) { auto f = [&]( SI k ) { const auto p = pd.point( k ); return ProviderSeedGrid<TK,V>( use_m ? gm : grid, k, double( p[ 0 ] ), double( p[ 1 ] ) ); }; method( name, by( f ), count( f ), false ); stats( name ); };
                bv.template operator()<2>( "B 2" );
                bv.template operator()<5120>( "B 5120" ); bv.template operator()<5121>( "B 5121" ); bv.template operator()<7168>( "B 7168" );
                for ( int v : { 0, 2 } ) {                // the same planes, in the same order, replayed from lists
                    std::vector<int> roff( n + 1, 0 ), rids;
                    Local &c = wk[ 0 ].c;
                    for ( SI k = 0; k < n; ++k ) {
                        c.load( dom );
                        const auto q = pd.point( k );
                        if ( v ) { RecordPlanes<ProviderSeedGrid<TK,2>> f{ { grid, k, double( q[ 0 ] ), double( q[ 1 ] ) }, rids }; run<true>( c, f ); }
                        else     { RecordPlanes<ProviderSeedGrid<TK,0>> f{ { grid, k, double( q[ 0 ] ), double( q[ 1 ] ) }, rids }; run<true>( c, f ); }
                        roff[ k + 1 ] = int( rids.size() );
                    }
                    auto r = [&]( SI k ) { const auto q = pd.point( k ); return ProviderFinalOnly<PD,TK>{ pd, rids.data() + roff[ k ], rids.data() + roff[ k + 1 ], { double( q[ 0 ] ), double( q[ 1 ] ) } }; };
                    method( v ? "replay B2" : "replay B", by( r ), count( r ), false );
                }
            }
            const char *he = std::getenv( "SDOT_RINGS_VORTOP" );
            SeedTree st;
            double t_st = 1e30;
            for ( int r = 0; r < 3; ++r ) { const double t0 = now(); st.build( pd, 4, 12, he ? std::atof( he ) : 1.5 ); t_st = std::min( t_st, now() - t0 ); }
            auto hier = [&]( SI k ) { const auto p = pd.point( k ); return ProviderSeedTree<TK>( st, k, double( p[ 0 ] ), double( p[ 1 ] ) ); };
            method( "B hier", by( hier ), count( hier ), false );
            std::fprintf( stderr, "VOR hier build ns/cell %.1f ( 1 thread ) depth %d B/seed %.1f\n", t_st * 1e9 / double( n ), st.depth, double( st.bytes() ) / double( n ) );
            std::vector<int> hoff( n + 1, 0 ), hids;
            for ( SI k = 0; k < n; ++k ) {
                Local &c = wk[ 0 ].c;
                diagram::make_cell( pd, c, k, dom );
                const size_t b0 = hids.size();
                for ( int e = 0; e < c.nb; ++e ) if ( c.cid[ e ] >= 0 ) hids.push_back( c.cid[ e ] );
                std::sort( hids.begin() + b0, hids.end() );
                hoff[ k + 1 ] = int( hids.size() );
            }
            const HintedSeeds<PD> hs{ { pd }, hoff, hids };
            auto h = [&]( SI k ) { return hs.template provider<TK>( k ); };
            auto l = [&]( SI k ) { const auto q = pd.point( k ); return ProviderFinalOnly<PD,TK>{ pd, hids.data() + hoff[ k ], hids.data() + hoff[ k + 1 ], { double( q[ 0 ] ), double( q[ 1 ] ) } }; };
            method( "A+final", by( h ), count( h ), false );
            method( "final", by( l ), count( l ), false );
            std::fprintf( stderr, "VOR grid build ns/cell %.1f ( 1 thread ) squares %d x %d\n", t_grid * 1e9 / double( n ), grid.gx, grid.gy );
        }
    }
    void guess_measures() {
        if constexpr ( voronoi_possible && ! groups ) {
            Carver cv{ scratch[ 0 ].data(), words };
            Local c; c.attach( cv, cap );
            guess_probe<PD,Local,TK>( pd, c, [&]( Local &l ) { l.load( dom ); }, [&]( SI k, Local &l ) { diagram::make_cell( pd, l, k, dom ); } );
        }
    }
    bool voronoi_done = false;
    int  voronoi_mode = [] { const char *e = std::getenv( "SDOT_RINGS_VOR" ); return e ? std::atoi( e ) : 1; }();   ///< 0: the weighted walk always
    bool equal_weights = false;                          ///< of the diagram ( `set_weights` )
    /// the cell of `k`; with equal weights, the tree without majorants ( the same planes, the same cell )
    bool make_cell( Local &c, SI k ) {
        if constexpr ( requires { pd.tree; pd.template provider<TK>( SI( 0 ) ); } ) {
            constexpr bool canonical = [] { if constexpr ( requires { Local::canonical; } ) return bool( Local::canonical ); else return false; }();
            if constexpr ( ! canonical )
                if ( equal_weights && voronoi_mode ) {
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
        rings.W.resize( n ); rings.lvl.resize( n ); rings.slack.resize( n );
        if constexpr ( ground ) rings_sk.assign( n, 0.0 );
        queue.run_threads( nt, [&]( int t ) {
            SI b, e; thread_range( n, t, nt, b, e );
            for ( SI k = b; k < e; ++k ) rings.W[ k ] = double( pd.weight( k ) );
        } );
        if ( ! voronoi_done && std::getenv( "SDOT_RINGS_VORPROBE" ) ) { voronoi_done = true; ensure_majorants(); if ( std::getenv( "SDOT_RINGS_GUESS" ) ) guess_measures(); else voronoi_probe(); }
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
            if ( rings3.img.n == 0 ) set_images( rings3.img );
            if ( fresh || ! rings3.zones_ready ) {
                if constexpr ( groups ) for ( SI k = 0; k < n; ++k ) rings3.forced[ k ] = pd.seed_parent( k ) >= 0;
                rings3.set_zones( pos );
            }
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
    /// EXPERIMENT ( `Morton.h` ), 3D: equal weights, every cell by A ( the tree without majorants ) and by the Morton tree; times, volumes, neighbours
    bool voronoi3_done = false;
    void voronoi_probe3() {
        if constexpr ( rings3_possible && ! is_periodic<PD>() && requires { pd.tree; } ) {
            const SI n = pd.nb_seeds();
            const UnweightedSeeds<PD> un{ pd };
            std::vector<double> vol( n ), vol0( n );
            std::vector<long long> key( n ), key0( n );
            struct alignas( 256 ) Work { Local c; long long planes; bool bad; };
            std::vector<Work> wk( nt );
            for ( int t = 0; t < nt; ++t ) { Carver cv{ scratch[ t ].data(), words }; wk[ t ].c.attach( cv, cap ); }
            const double tiny = 1e-9 * std::pow( double( n ), -2.0 / 3 );
            auto loop_once = [&]( auto &&make, bool counting ) {
                const double t0 = now();
                queue.run_threads( nt, [&]( int t ) {
                    wk[ t ].planes = 0; wk[ t ].bad = false;
                    Local &c = wk[ t ].c;
                    double sum = 0;
                    diagram::for_each_seed<PD>( n, t, nt, [&]( SI k ) {
                        if ( ! make( t, k, c ) ) { wk[ t ].bad = true; return false; }
                        if ( counting ) {
                            long long h = 0;
                            c.template for_each_facet<double>( [&]( int cut, double m ) { if ( m > tiny ) h += ( long long )( ( unsigned long long )( c.cid[ cut ] + 100 ) * 0x9E3779B97F4A7C15ull >> 8 ); } );
                            vol[ k ] = double( c.template measure<double>() ); key[ k ] = h;
                        } else
                            sum += double( c.nb_vertices() );
                        return true;
                    } );
                    if ( sum == 0.123456789 ) std::fprintf( stderr, "." );
                } );
                return now() - t0;
            };
            // a cell out of room ( `NO_ROOM` ): the room doubled and the whole loop again, as `measures` does -- not a failure
            auto loop = [&]( auto &&make, bool counting ) {
                while ( true ) {
                    const double t = loop_once( make, counting );
                    bool bad = false;
                    for ( auto &w : wk ) bad |= w.bad;
                    if ( ! bad ) return t;
                    cap *= 2;
                    grow_scratch();
                    ++nb_overflowed;
                    for ( int i = 0; i < nt; ++i ) { Carver cv{ scratch[ i ].data(), words }; wk[ i ].c.attach( cv, cap ); }
                }
            };
            auto method = [&]( const char *name, auto &&fast, auto &&slow, bool ref ) {
                double best = 1e30;
                for ( int r = 0; r < 3; ++r ) best = std::min( best, loop( fast, false ) );
                loop( slow, true );
                long long np = 0; bool bad = false;
                for ( auto &w : wk ) { np += w.planes; bad |= w.bad; }
                if ( ref ) { vol0 = vol; key0 = key; }
                double dv = 0, s = 0; long long dk = 0;
                for ( SI k = 0; k < n; ++k ) { dv = std::max( dv, std::fabs( vol[ k ] - vol0[ k ] ) ); s += vol[ k ]; dk += key[ k ] != key0[ k ]; }
                std::fprintf( stderr, "VOR %-9s n %lld nt %d | ns/cell %.1f planes %.2f | dv x n %.1e other neighbours %lld vol sum - 1 %.1e bad %d cap %lld\n", name,
                              ( long long ) n, nt, best * 1e9 / double( n ), double( np ) / double( n ), dv * double( n ), dk, s - 1, int( bad ), ( long long ) cap );
            };
            auto by = [&]( auto &&prov ) { return [&, prov]( int, SI k, Local &c ) { if ( ! c.load( dom ) ) return false; auto f = prov( k ); return run<true>( c, f ) != CutStatus::NO_ROOM; }; };
            auto count = [&]( auto &&prov ) { return [&, prov]( int t, SI k, Local &c ) { if ( ! c.load( dom ) ) return false; CountPlanes<DECAYED_TYPE_OF( prov( k ) )> f{ prov( k ), wk[ t ].planes }; return run<true>( c, f ) != CutStatus::NO_ROOM; }; };
            auto a = [&]( SI k ) { return un.template provider<TK>( k ); };
            method( "A tree", by( a ), count( a ), true );
            std::vector<int> perm( n );
            for ( SI k = 0; k < n; ++k ) perm[ k ] = int( k );
            { uint64_t s = 12345; for ( SI k = n - 1; k > 0; --k ) { s = s * 6364136223846793005ull + 1442695040888963407ull; std::swap( perm[ k ], perm[ ( s >> 33 ) % uint64_t( k + 1 ) ] ); } }
            std::vector<double> X[ 3 ];
            const double *xp[ 3 ];
            for ( int d = 0; d < 3; ++d ) { X[ d ].resize( n ); xp[ d ] = X[ d ].data(); }
            for ( SI i = 0; i < n; ++i ) { const auto p = pd.point( perm[ i ] ); for ( int d = 0; d < 3; ++d ) X[ d ][ i ] = double( p[ d ] ); }
            auto runner = [&]( int T, auto &&job ) { queue.run_threads( T, job ); };
            const char *me = std::getenv( "SDOT_RINGS_VORMORTON" );
            for ( const char *c = me ? me : "8"; *c; ) {
                const int leaf = std::atoi( c );
                while ( *c && *c != ',' ) ++c;
                if ( *c ) ++c;
                MortonTree<TK,3> mt; mt.leaf = leaf;
                double tb = 1e30, tk = 0, ts = 0, tt = 0;
                for ( int r = 0; r < 5; ++r ) { MortonTree<TK,3> m2; m2.leaf = leaf; const double t0 = now(); m2.build( runner, now, nt, int( n ), xp ); const double t = now() - t0; if ( t < tb ) { tb = t; tk = m2.t_keys; ts = m2.t_sort; tt = m2.t_tree; } }
                mt.build( runner, now, nt, int( n ), xp );
                std::vector<int> ids( n ), where( n );
                for ( SI q = 0; q < n; ++q ) { ids[ q ] = perm[ mt.rank[ q ] ]; where[ ids[ q ] ] = int( q ); }
                long long nl = 0, sl = 0; for ( const auto &nd : mt.nodes ) if ( nd.right < 0 ) { ++nl; sl += nd.end - nd.beg; }
                std::fprintf( stderr, "MORTON build leaf %d n %lld nt %d | ns/seed %.1f ( keys %.1f sort %.1f tree %.1f ) | nodes %zu leaves %lld avg %.2f depth %d | B/seed %.1f\n", leaf, ( long long ) n, nt,
                              tb * 1e9 / double( n ), tk * 1e9 / double( n ), ts * 1e9 / double( n ), tt * 1e9 / double( n ), mt.nodes.size(), nl, double( sl ) / double( std::max( nl, 1LL ) ), mt.depth, double( mt.bytes() ) / double( n ) );
                char name[ 32 ];
                std::snprintf( name, sizeof( name ), "M %d", leaf );
                auto fast = [&]( SI q ) { return ProviderMorton<TK,3,0>( mt, ids.data(), int( q ) ); };
                auto slow = [&]( SI k ) { return ProviderMorton<TK,3,0>( mt, ids.data(), where[ k ] ); };
                method( name, by( fast ), count( slow ), false );
            }
        }
    }
    void measures_by_rings3( std::vector<double> &a_all, std::vector<Facet> *fa ) {
        look_at_weights();
        if ( ! voronoi3_done && std::getenv( "SDOT_RINGS_VORPROBE" ) ) { voronoi3_done = true; ensure_majorants(); voronoi_probe3(); }
        double *a = a_all.data() + off;
        const SI n = pd.nb_seeds();
        struct alignas( 256 ) Work { Local c, piece; };
        std::vector<Work> wk( nt );
        rings3.lvl.resize( n ); rings3.slack.resize( n );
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

    /// DIMENSION >= 3: the cells that keep their topology, the others by the walk, until every facet is the same from both sides
    bool kinetic_ready() {
        if constexpr ( kinetic_possible ) {
            Carver cv{ scratch[ 0 ].data(), words };
            Local c;
            c.attach( cv, cap );
            const bool l = c.load( dom ), ok = l && kin.set_walls( c, int( pd.nb_seeds() ) );
            if ( kin.img.n == 0 ) set_images( kin.img );
            if ( ! ok && rings_mode >= 2 ) { std::fprintf( stderr, "RINGS n %lld D %d not ready: load %d unbounded %d nc %d ids", ( long long ) pd.nb_seeds(), D, int( l ), int( c.unbounded ), c.nc ); for ( int k = 0; k < c.nc && k < 12; ++k ) std::fprintf( stderr, " %d", c.cid[ k ] ); std::fprintf( stderr, "\n" ); }
            return ok;
        } else
            return false;
    }
    void measures_by_kinetic( std::vector<double> &a_all, std::vector<Facet> *fa ) {
        ensure_majorants();
        double *a = a_all.data() + off;
        const SI n = pd.nb_seeds();
        struct alignas( 256 ) Work { Local c, piece; std::vector<Facet> again; std::vector<int> walked, start, olds, bad; void clear() { walked.clear(); start.clear(); olds.clear(); } };
        std::vector<Work> wk( nt );
        std::vector<char> stale( n, 0 );
        auto attach = [&] {
            for ( int t = 0; t < nt; ++t ) {
                Carver cv{ scratch[ t ].data(), words };
                wk[ t ].c.attach( cv, cap );
                if constexpr ( nbc > 1 ) wk[ t ].piece.attach( cv, cap );
                else                     wk[ t ].piece = wk[ t ].c;
            }
        };
        attach();
        // too few cells to keep ( on a sample ): a plain sweep, which only stores the topologies
        bool all = ! kin.ready;
        if ( ! all ) {
            const SI m = std::min<SI>( n, 512 );
            std::atomic<SI> no{ 0 };
            queue.run_threads( nt, [&]( int t ) {
                SI b, e, f = 0; thread_range( m, t, nt, b, e );
                for ( SI q = b; q < e; ++q ) f += ! kin.keeps( wk[ t ].c, q * n / m, pd );
                no += f;
            } );
            all = no > m * 7 / 10;
        }
        // the cells walked at the previous sweep whose facets are not the same from both sides ( seeds the doubles do not separate,
        // degenerate vertices ) cannot be kept: the certificate starts from a diagram that fits together
        if ( ! all )
            queue.run_threads( nt, [&]( int t ) {
                diagram::for_each_seed<PD>( n, t, nt, [&]( SI k ) {
                    if ( kin.state[ k ].load( std::memory_order_relaxed ) ) kin.check_fit( int( k ) );
                    return true;
                } );
            } );
        // one cell: kept if it may be, walked otherwise ( `force`: walked )
        auto one = [&]( int t, SI k, bool force, std::vector<Facet> &fv ) {
            Work &w = wk[ t ];
            Local &c = w.c;
            const bool kept = ! force && ! ( groups && pd.seed_parent( k ) >= 0 ) && kin.keeps( c, k, pd );
            kin.state[ k ].store( kept ? 0 : 1, std::memory_order_relaxed );
            if ( ! kept ) {
                if ( ! diagram::make_cell( pd, c, k, dom ) )
                    return false;
                c.tidy();
                if ( ! all ) {                           // ( those of its neighbours that it loses have to know )
                    w.walked.push_back( int( k ) );
                    w.start.push_back( int( w.olds.size() ) );
                    for ( int id : kin.topo[ k ].cid )
                        if ( id >= 0 ) w.olds.push_back( id );
                }
                kin.store( c, k );
                if constexpr ( requires { PD::has_memo; } )
                    if constexpr ( PD::has_memo )
                        diagram::memorize( c, k, pd.memo_nbrs, pd.memo_counts );
            }
            const SI i = pd.user_id( k );
            double cs = 0;
            const size_t f0 = fv.size();
            if ( ! measure_and_facets_of( pd, k, c, w.piece, *dist, a[ i ], [&]( SI j, double cij ) { fv.push_back( Facet{ off + i, off + pd.user_id( j ), cij } ); }, fa != nullptr, ground ? &cs : nullptr ) ) {
                fv.resize( f0 );
                return false;
            }
            if ( ground && fa != nullptr && cs > 0 ) {
                fv.push_back( Facet{ off + i, 0, cs } );
                fv.push_back( Facet{ 0, off + i, cs } );
            }
            return true;
        };
        for ( ;; ) {
            std::atomic<bool> overflowed{ false };
            queue.run_threads( nt, [&]( int t ) {
                fa_th[ t ].clear();
                wk[ t ].clear();
                diagram::for_each_seed<PD>( n, t, nt, [&]( SI k ) {
                    if ( one( t, k, all, fa_th[ t ] ) ) return true;
                    overflowed = true;
                    return false;
                } );
            } );
            if ( ! overflowed ) break;
            all = true;                                  // ( a sweep half done: every cell walked )
            cap *= 2;
            grow_scratch();
            ++nb_overflowed;
            attach();
        }
        kin.ready = true;
        long long walked = 0, again = 0, rounds = 0, todo = 0;
        auto count = [&] { todo = 0; for ( auto &w : wk ) todo += ( long long ) w.walked.size(); };
        count();
        walked = all ? n : todo;
        while ( ! all && todo && walked < n ) {
            ++rounds;
            queue.run_threads( nt, [&]( int t ) {
                Work &w = wk[ t ];
                w.bad.clear();
                auto mark = [&]( int i ) { char x = 0; if ( kin.state[ i ].compare_exchange_strong( x, 2 ) ) w.bad.push_back( i ); };
                for ( size_t q = 0; q < w.walked.size(); ++q ) {
                    const int k = w.walked[ q ];
                    const int *ob = w.olds.data() + w.start[ q ], *oe = w.olds.data() + ( q + 1 < w.walked.size() ? size_t( w.start[ q + 1 ] ) : w.olds.size() );
                    const auto &T = kin.topo[ k ];
                    if ( T.nv == 0 ) {                   // empty: whoever has a facet with it is wrong; no room to keep it: they cannot tell
                        for ( int id : T.cid ) if ( id >= 0 ) { const int j = kin.img.seed_of( id ); if ( kin.state[ j ] == 0 ) mark( j ); }
                        for ( ; ob != oe; ++ob ) { const int j = kin.img.seed_of( *ob ); if ( kin.state[ j ] == 0 && kin.sees( j, k, *ob ) ) mark( j ); }
                        continue;
                    }
                    for ( int id : T.cid ) if ( id >= 0 ) { const int j = kin.img.seed_of( id ); if ( kin.state[ j ] == 0 && ! kin.same( k, id ) ) mark( j ); }
                    for ( ; ob != oe; ++ob ) { const int j = kin.img.seed_of( *ob ); if ( kin.state[ j ] == 0 && ! kin.same( k, *ob ) ) mark( j ); }
                }
            } );
            for ( auto &w : wk ) w.clear();
            std::vector<int> bad;
            for ( auto &w : wk ) bad.insert( bad.end(), w.bad.begin(), w.bad.end() );
            if ( bad.empty() ) break;
            for ( int i : bad ) stale[ i ] = 1;
            again += ( long long ) bad.size();
            walked += ( long long ) bad.size();
            for ( ;; ) {
                std::atomic<bool> overflowed{ false };
                std::vector<char> done( bad.size(), 0 );
                for ( size_t q = 0; q < bad.size(); ++q ) done[ q ] = kin.state[ bad[ q ] ] == 1;
                std::atomic<size_t> next{ 0 };
                queue.run_threads( nt, [&]( int t ) {
                    for ( size_t q; ( q = next.fetch_add( 1 ) ) < bad.size(); )
                        if ( ! done[ q ] && ! one( t, bad[ q ], true, wk[ t ].again ) ) { kin.state[ bad[ q ] ] = 2; overflowed = true; }
                } );
                if ( ! overflowed ) break;
                cap *= 2;
                grow_scratch();
                ++nb_overflowed;
                attach();
            }
            count();
        }
        kin.nb_walked += walked; kin.nb_again += again;
        if ( fa ) {
            fa->clear();
            if ( again ) {
                std::vector<char> old( n + off, 0 );
                for ( SI k = 0; k < n; ++k ) if ( stale[ k ] ) old[ off + pd.user_id( k ) ] = 1;
                queue.run_threads( nt, [&]( int t ) { std::erase_if( fa_th[ t ], [&]( const Facet &f ) { return old[ f.i ] || ( ground && f.i == 0 && old[ f.j ] ); } ); } );
            }
            for ( auto &v : fa_th ) fa->insert( fa->end(), v.begin(), v.end() );
            for ( auto &w : wk ) fa->insert( fa->end(), w.again.begin(), w.again.end() );
        }
        if constexpr ( ground ) {
            double s = 0;
            for ( SI i = 0; i < n; ++i ) s += a[ i ];
            a_all[ 0 ] = total_mass - s;
        }
        if ( rings_mode >= 2 )
            std::fprintf( stderr, "RINGS n %lld D %d have %d | walked %.2f %% ( again %.2f %%, rounds %lld ) | %.1f MB\n", ( long long ) n, D, int( ! all ), 100. * walked / n, 100. * again / n, rounds, kin.bytes.load() * 1e-6 );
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
        if constexpr ( kinetic_possible ) {
            if ( rings_mode && kinetic_mode && kinetic_ready() ) {
                measures_by_kinetic( a_all, fa );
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
