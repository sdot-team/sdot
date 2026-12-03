#pragma once

// =====================================================================================
// NEWTON ON A DIAGRAM WITH GROUPS ( `PowerDiagram( groups = ... )`, `groups.py`, `diagram/Common.h::group_plane` ).
//
// The groups are a TREE OF AGGREGATES: seeds much closer to one another than to the rest, nested ( a pair `1e-12` apart inside a
// pair `1e-5` apart ). An aggregate `A` has a frame of scale `s_A`, in which each child ( a seed or a nested aggregate ) has a
// virtual weight `v`; its true weight is `W_A + o_A^2 v` ( `o_A` the OUTER scale: `s_A`, or 0 for exact duplicates, whose virtual
// weights only split their site ). The plane between two seeds lives in the frame of their lowest common aggregate, where it
// slides with their weights `V` there ( `diagram/Common.h::frame_weight` ). Built once, from the positions; fixed during Newton.
//
// THE UNKNOWNS, one per seed ( `x`, user order, the sink first when there is one ): the smallest seed `i` of a node is the slot of
// the TOPMOST node it is the smallest seed of -- a root's outer weight `W_R` ( a lone seed is its own root ), or the virtual weight
// `v` of a child that is not the first of its parent ( the first one is the GAUGE of its aggregate, `v = 0` ). As many slots as
// seeds: each aggregate trades the slot of its first child for its own.
//
// THE JACOBIAN is block triangular by LEVELS. Summed over the seeds of a node, the masses do not see the planes inside it: the
// ROOT LEVEL is the laplacian of the facets between roots, the rows and columns of each root summed ( `aggregated`: the members are
// linked to their root, so that the solvers keep the size, the order and the gauge of the seeds ), solved by the solver of the
// transport. Then, per aggregate, top-down, a small dense block on its children ( but the first ): the facets between two of its
// children ( in its frame, of order one -- well conditioned ), and the facets out of it, through `o_A^2`. The coupling between
// levels -- an inner weight moves the outer weights by `o^2 v`, of relative size `( o_child / s_parent )^2 ~ kappa^2` -- is handled
// EXACTLY, by ELIMINATION ( `direction_exact`, the default ): the inner slots of each cluster of touching trees are a small dense
// block, eliminated against the root slots they touch, so that the root level is ONE solve of a laplacian assembled like the
// plain one ( the members' rows replaced, a few couplings added ) -- the grouped iteration then costs what the plain one does, plus
// dense work in the size of the clusters. Measured ( 1e6 uniform seeds, two pairs; Mac 8 threads ): per iteration t_asm 50 -> 26
// ms, the time outside the counters 120 -> 6 ms ( the plain solve: 24 and 50 ), t_lin the plain one's; node14 64 threads, a
// gaussian target on them, 151 iterations: 131.6 -> 66.5 s ( `fix-groups-cost.md` ). A cluster too large for a dense block
// ( `max_inner`, `max_border` ) takes the former way: BLOCK GAUSS-SEIDEL on the residual, each block solving for a CORRECTION
// from the residual of its sums at the current direction, a root solve per sweep; one sweep when the tree only holds exact
// duplicates ( whose virtual weights move no outer weight ).
// =====================================================================================

#include "Laplacian.h"
#include "Linear.h"
#include <algorithm>
#include <cmath>
#include <memory>
#include <vector>

namespace sdot {
namespace sdotplan {

struct GroupStructure {
    bool                active = false;
    SI                  n = 0;               ///< the unknowns ( the sink included )
    SI                  m = 0;               ///< the aggregates
    std::vector<SI>     parent;              ///< per seed: its aggregate, or -1
    std::vector<SI>     agg_parent;          ///< per aggregate: its parent, or -1 ( a parent before its children )
    std::vector<double> agg_scale, agg_outer;
    std::vector<double> sv_init, av_init;    ///< the virtual weights the diagram came with ( per seed, per aggregate )
    int                 sweeps = 30;         ///< block Gauss-Seidel sweeps at most, when an aggregate holds distinct positions ...
    double              sweep_rtol = 1e-9;   ///< ... until the corrections are below this, relatively to the direction
    int                 nb_sweeps = 0;       ///< the sweeps done, in all
    bool                exact = true;        ///< coupled aggregates eliminated ( `direction_exact` ), else the sweeps

    // derived ( `build` )
    std::vector<SI>     agg_first;           ///< the smallest seed of each aggregate
    std::vector<SI>     root_of;             ///< per seed: the smallest seed of its root ( itself when alone )
    std::vector<SI>     agg_root;            ///< per aggregate: its root aggregate
    SI                  max_tree = 0;        ///< the seeds of the largest tree
    SI                  max_expand = 64;     ///< trees up to this size: a root stands for its seeds in the crossings ( else the seed-level pattern )
    bool expand_roots() const { return linear().max_tree <= max_expand; }   ///< ( the trees of the linear view, `make_linear_view` )
    std::vector<SI>     kids, k_begin;       ///< per aggregate, CSR: its children as nodes ( `< n`: a seed, else `n + aggregate` )
    std::vector<SI>     below, b_begin;      ///< per aggregate, CSR: all the seeds below it
    std::vector<char>   root_slot;           ///< per unknown: the outer weight of a root ( the gauge moves it )
    bool                coupled = false;     ///< an aggregate of distinct positions: the levels are coupled ( sweeps )

    SI   node_parent( SI node ) const { return node < n ? parent[ node ] : agg_parent[ node - n ]; }
    SI   node_first( SI node ) const { return node < n ? node : agg_first[ node - n ]; }
    double scale_of( SI a ) const { return a < 0 ? 1.0 : agg_scale[ a ]; }

    /// the seeds of the tree of member `j` ( `[ b, e )` in `below` )
    void tree_seeds( SI j, SI &b, SI &e ) const { const SI a = agg_root[ parent[ j ] ]; b = b_begin[ a ]; e = b_begin[ a + 1 ]; }

    bool level0( SI i ) const { return ! active || root_slot[ i ]; }
    SI   nb_groups() const { SI r = 0; for ( SI a = 0; a < m; ++a ) r += agg_parent[ a ] < 0; return r; }

    /// the counters of a solve's stats: the roots, the seeds in them, the exact duplicates ( but the first of each site )
    void counts( double &nb_roots, double &nb_members, double &nb_dups ) const {
        nb_roots = nb_members = nb_dups = 0;
        for ( SI a = 0; a < m; ++a ) nb_roots += agg_parent[ a ] < 0;
        for ( SI i = 0; i < n; ++i ) {
            if ( parent[ i ] < 0 ) continue;
            nb_members += 1;
            nb_dups += agg_outer[ parent[ i ] ] == 0 && agg_first[ parent[ i ] ] != i;
        }
    }

    /// the derived arrays, from `parent`, `agg_parent`, `agg_scale`, `agg_outer` ( set by the caller )
    void build() {
        active = m > 0;
        agg_first.assign( m, n );
        for ( SI i = 0; i < n; ++i ) if ( parent[ i ] >= 0 ) agg_first[ parent[ i ] ] = std::min( agg_first[ parent[ i ] ], i );
        for ( SI a = m - 1; a >= 0; --a ) if ( agg_parent[ a ] >= 0 ) agg_first[ agg_parent[ a ] ] = std::min( agg_first[ agg_parent[ a ] ], agg_first[ a ] );
        agg_root.resize( m );
        for ( SI a = 0; a < m; ++a ) agg_root[ a ] = agg_parent[ a ] < 0 ? a : agg_root[ agg_parent[ a ] ];
        skip.assign( n, 0 );
        for ( SI i = 0; i < n; ++i ) skip[ i ] = parent[ i ] >= 0;
        loc.assign( n, -1 );
        root_of.resize( n );
        for ( SI i = 0; i < n; ++i ) root_of[ i ] = parent[ i ] < 0 ? i : agg_first[ agg_root[ parent[ i ] ] ];
        // the children
        k_begin.assign( m + 1, 0 );
        for ( SI i = 0; i < n; ++i ) if ( parent[ i ] >= 0 ) ++k_begin[ parent[ i ] + 1 ];
        for ( SI a = 0; a < m; ++a ) if ( agg_parent[ a ] >= 0 ) ++k_begin[ agg_parent[ a ] + 1 ];
        for ( SI a = 0; a < m; ++a ) k_begin[ a + 1 ] += k_begin[ a ];
        kids.resize( k_begin[ m ] );
        std::vector<SI> at( k_begin.begin(), k_begin.end() - 1 );
        for ( SI i = 0; i < n; ++i ) if ( parent[ i ] >= 0 ) kids[ at[ parent[ i ] ]++ ] = i;
        for ( SI a = 0; a < m; ++a ) if ( agg_parent[ a ] >= 0 ) kids[ at[ agg_parent[ a ] ]++ ] = n + a;
        // the seeds below each aggregate
        b_begin.assign( m + 1, 0 );
        for ( SI i = 0; i < n; ++i ) for ( SI a = parent[ i ]; a >= 0; a = agg_parent[ a ] ) ++b_begin[ a + 1 ];
        for ( SI a = 0; a < m; ++a ) b_begin[ a + 1 ] += b_begin[ a ];
        below.resize( b_begin[ m ] );
        at.assign( b_begin.begin(), b_begin.end() - 1 );
        for ( SI i = 0; i < n; ++i ) for ( SI a = parent[ i ]; a >= 0; a = agg_parent[ a ] ) below[ at[ a ]++ ] = i;
        // the slots of the roots
        root_slot.assign( n, 1 );
        for ( SI a = 0; a < m; ++a )
            for ( SI q = k_begin[ a ]; q < k_begin[ a + 1 ]; ++q )
                if ( node_first( kids[ q ] ) != agg_first[ a ] ) root_slot[ node_first( kids[ q ] ) ] = 0;
        coupled = false;
        for ( SI a = 0; a < m; ++a ) coupled |= agg_outer[ a ] > 0;
        max_tree = 0;
        for ( SI a = 0; a < m; ++a ) if ( agg_parent[ a ] < 0 ) max_tree = std::max( max_tree, b_begin[ a + 1 ] - b_begin[ a ] );
        make_linear_view();
    }

    // ---------------------------------------------------------------------------------------------------------------------------
    // THE LINEAR VIEW: LARGE TREES DISSOLVED FOR THE DIRECTION ( fix-groups-extent, 02/12 ). A tree of more inner slots than
    // `max_inner` cannot be a dense block ( `eliminate` refuses it ): a CHAIN or a SHEET of seeds `1e-9` apart is one aggregate of
    // all its points ( its linkage height passes `kappa`, `groups.py::Groups.extended` ), and a dense block on it is `O( N^3 )` --
    // 2000 members 5.5 s against 1.0 s plain, 1e5 members 80 GB. Its levels are coupled through its EXTENT, `( L / gap )^2`, not
    // `kappa^2`: the sweeps crawl too. Such a root is DISSOLVED for the linear solve, top-down until each tree left fits: its
    // children become roots ( a seed a lone cell, an aggregate the root of its own tree ), with their TRUE weights as unknowns,
    // so that the root level is the plain laplacian on them -- sparse, its couplings positive, one solve of the multigrid -- the
    // facets in a dissolved frame `F` taken to true weights ( `c / lin_fac[ F ]`, `lin_fac[ F ] = dW / dV^F` ), and the trees
    // left eliminated as before. The diagram keeps every frame: only the direction is read in true weights there, and comes
    // back to the slots by `v_c = ( W_c - W_gauge ) / lin_fac[ D ]` -- what a plane between two of its children moves is then
    // known to `eps |d| / ( 2 h )` ( `h` their distance ): `3e-10` of the move for `h = 1e-9` in cells of `3e-3`. Aggregates of
    // exact duplicates are never dissolved ( no true weight tells them apart ). THE GUARD: no dense block of more than
    // `max_inner` children is ever formed for a coupled aggregate.
    // ---------------------------------------------------------------------------------------------------------------------------
    bool                              is_view = false;   ///< ( this structure is the linear view of another one )
    std::vector<char>                 dissolved;         ///< per aggregate: dissolved in the linear view
    std::vector<double>               lin_fac;           ///< per aggregate: `dW / dV^F` when dissolved ( the true weight per frame weight ), else 1
    std::shared_ptr<GroupStructure>   lview;              ///< the linear view, when an aggregate is dissolved
    std::vector<SI>                   pseudo;            ///< ( in the view ) the members of the original that are cells here
    const GroupStructure             *og = nullptr;      ///< ( in the view, during a solve ) the original structure
    const GroupStructure &linear() const { return lview ? *lview : *this; }
    SI nb_dissolved() const { SI r = 0; for ( char c : dissolved ) r += c; return r; }

    /// a facet's coefficient with respect to the weights of its frame HERE ( in the view: a dissolved frame's is taken to true weights )
    double cf( const Facet &e ) const {
        if ( ! og || e.i < 0 || e.i >= n || e.j < 0 || e.j >= n ) return e.c;
        const SI F = og->common( e.i, e.j );
        return F >= 0 && og->dissolved[ F ] ? e.c / og->lin_fac[ F ] : e.c;
    }

    void make_linear_view() {
        lview.reset();
        dissolved.assign( m, 0 );
        lin_fac.assign( m, 1.0 );
        if ( is_view || ! coupled ) return;
        bool any = false;
        for ( SI a = 0; a < m; ++a ) {                   // ( top-down: a dissolved root's children are tested after it )
            const SI p = agg_parent[ a ];
            const bool top = p < 0 || dissolved[ p ];
            if ( top && agg_outer[ a ] > 0 && b_begin[ a + 1 ] - b_begin[ a ] - 1 > max_inner ) {
                dissolved[ a ] = 1;
                const double r = agg_outer[ a ] / scale_of( p );
                lin_fac[ a ] = r * r * ( p >= 0 ? lin_fac[ p ] : 1.0 );
                any = true;
            }
        }
        if ( ! any ) return;
        auto V = std::make_shared<GroupStructure>();
        V->is_view = true;
        V->n = n;
        V->sweeps = sweeps; V->sweep_rtol = sweep_rtol; V->exact = exact;
        V->max_inner = max_inner; V->max_border = max_border; V->max_expand = max_expand;
        std::vector<SI> nid( m, -1 );
        SI mv = 0;
        for ( SI a = 0; a < m; ++a ) if ( ! dissolved[ a ] ) nid[ a ] = mv++;
        V->m = mv;
        V->agg_parent.resize( mv ); V->agg_scale.resize( mv ); V->agg_outer.resize( mv ); V->av_init.assign( mv, 0.0 );
        for ( SI a = 0; a < m; ++a ) {
            if ( dissolved[ a ] ) continue;
            const SI p = agg_parent[ a ], v = nid[ a ];
            V->agg_scale[ v ] = agg_scale[ a ];
            if ( p >= 0 && ! dissolved[ p ] ) { V->agg_parent[ v ] = nid[ p ]; V->agg_outer[ v ] = agg_outer[ a ]; continue; }
            V->agg_parent[ v ] = -1;                     // ( its ancestors all dissolved: `o' = o_a prod o_D / s_D`, a true scale )
            double o = agg_outer[ a ];
            for ( SI c = p; c >= 0; c = agg_parent[ c ] ) o *= agg_outer[ c ] / agg_scale[ c ];
            V->agg_outer[ v ] = o;
        }
        V->parent.assign( n, -1 );
        V->sv_init.assign( n, 0.0 );
        V->pseudo.clear();
        for ( SI i = 0; i < n; ++i ) {
            if ( parent[ i ] < 0 ) continue;
            if ( dissolved[ parent[ i ] ] ) V->pseudo.push_back( i );
            else                            V->parent[ i ] = nid[ parent[ i ] ];
        }
        V->is_pseudo.assign( n, 0 );
        for ( SI i : V->pseudo ) V->is_pseudo[ i ] = 1;
        V->build();
        lview = V;
    }

    /// the direction in the slots here from the view's ( `dv` ): the children of a dissolved aggregate, their virtual weights from the
    /// true ones of their first seeds ( each one a root slot of the view )
    void from_view( const std::vector<double> &dv, std::vector<double> &d ) const {
        d = dv;
        for ( SI a = 0; a < m; ++a ) {
            if ( ! dissolved[ a ] ) continue;
            const SI g = agg_first[ a ];
            for ( SI q = k_begin[ a ]; q < k_begin[ a + 1 ]; ++q ) {
                const SI f = node_first( kids[ q ] );
                if ( f != g ) d[ f ] = ( dv[ f ] - dv[ g ] ) / lin_fac[ a ];
            }
        }
    }

    double floor_next = 0;                           ///< ( the linear solver's `floor` for the next solve of `direction_exact` )
    int    view_refine = 8;                          ///< corrections of the view's direction at most ( see `direction` ) ...
    double view_rtol = 1e-3;                         ///< ... each solve of the view to this relative residual ...
    double view_tol = 1e-6;                          ///< ... until the exact residual is under this, relatively to `b`
    int    view_max_iter = 100;                      ///< ... in at most this many iterations ( a chain `1e-9` apart: the multigrid's CG
                                                     ///<     stalled at times, 20000 iterations, though the exact residual was already down )
    int    nb_refines = 0;                           ///< the view's solves, in all
    bool   reuse_L = false;                          ///< ( `direction_exact`: the laplacian of the last call, not assembled again )

    /// `r = b - J d` seed by seed: each facet's flux `c ( V_i - V_j )` in the frame of the lowest common aggregate of its seeds, with
    /// the measure of the row's cell ( the derivative of that cell's mass, as the dense blocks read it; `Laplacian::symmetrize`'s
    /// coefficients were tried here: on a chain `1e-9` apart with rows along it, Newton then took 200 iterations instead of 39 ).
    /// In parallel over the rows, from a CSR of the facets' indices by row ( `fa` comes row by row, possibly in several runs )
    void seed_residual( const std::vector<Facet> &fa, const std::vector<double> &b, const std::vector<double> &d, std::vector<double> &r ) const {
        const SI nf = SI( fa.size() );
        std::vector<SI> rp( n + 1, 0 ), ix( nf );
        for ( const Facet &e : fa ) if ( e.i >= 0 && e.i < n ) ++rp[ e.i + 1 ];
        for ( SI i = 0; i < n; ++i ) rp[ i + 1 ] += rp[ i ];
        {
            std::vector<SI> at( rp.begin(), rp.end() - 1 );
            for ( SI q = 0; q < nf; ++q ) if ( fa[ q ].i >= 0 && fa[ q ].i < n ) ix[ at[ fa[ q ].i ]++ ] = q;
        }
        r.resize( n );
        const int T = n < 16384 ? 1 : std::max( cpu_thread_pool().nb_workers(), 1 );
        auto slice = [&]( int t ) {
            for ( SI i = n * t / T; i < n * ( t + 1 ) / T; ++i ) {
                double acc = 0;
                for ( SI u = rp[ i ]; u < rp[ i + 1 ]; ++u ) {
                    const Facet &e = fa[ ix[ u ] ];
                    const SI j = e.j;
                    if ( j < 0 || j >= n || j == i ) continue;
                    const SI F = common( i, j );
                    acc += e.c * ( frame_weight( d, i, F ) - frame_weight( d, j, F ) );
                }
                r[ i ] = b[ i ] - acc;
            }
        };
        if ( T == 1 ) slice( 0 ); else cpu_thread_pool().run_threads( T, slice );
    }

    /// ( `Laplacian::Merge::scale` ) the rows of the view's cells that are members of the original: their facets OF `fa` in a
    /// dissolved frame taken to true weights, in place after the copy ( no copy of the facets ). Read from the assembly's runs
    /// ( their source and where they went ): the extra facets of the elimination, true already, are left as they are -- they were
    /// first divided too, and a pair `1e-15` apart nested in a chain came out with couplings of `3e17` ( `1e4` truly )
    static void scale_pseudo_rows( const void *ctx, Laplacian &L ) {
        const GroupStructure &g = *static_cast<const GroupStructure *>( ctx );
        auto slice = [&]( int t ) {
            for ( const Laplacian::Run &r : L.runs[ t ] ) {
                if ( r.f != g.fa_src || r.b >= r.e ) continue;
                const SI i = r.f[ r.b ].i;
                if ( i < 0 || i >= g.n || ! g.is_pseudo[ i ] ) continue;
                for ( SI k = r.b, p = r.i; k < r.e; ++k, ++p ) {
                    const SI j = r.f[ k ].j;
                    if ( j < 0 || j >= g.n ) continue;
                    const SI F = g.og->common( i, j );
                    if ( F >= 0 && g.og->dissolved[ F ] ) L.c[ p ] /= g.og->lin_fac[ F ];
                }
            }
        };
        const int T = int( L.runs.size() );
        if ( T == 1 ) slice( 0 ); else cpu_thread_pool().run_threads( T, slice );
    }
    std::vector<char> is_pseudo;                     ///< ( in the view ) per seed: in `pseudo`
    const Facet      *fa_src = nullptr;              ///< ( in the view, during an assembly ) the facets of the diagram

    /// the value of node `node` in `x` ( unknowns, or a direction ): a root's outer weight, a child's virtual weight ( 0 for the
    /// first child of its aggregate: the gauge )
    template<class X> double value( const X &x, SI node ) const {   // ( `X`: a vector or a pointer )
        const SI p = node_parent( node ), f = node_first( node );
        if ( p < 0 ) return x[ f ];
        return f == agg_first[ p ] ? 0.0 : x[ f ];
    }

    /// the weight of seed `i` in the frame of aggregate `L` ( `-1`: the outer weight ), for the unknowns ( or direction ) `x`
    template<class X> double frame_weight( const X &x, SI i, SI L ) const {
        double V = value( x, i );
        for ( SI a = parent[ i ]; a != L; ) {
            const SI p = agg_parent[ a ];
            const double r = agg_outer[ a ] / scale_of( p );
            V = value( x, n + a ) + r * r * V;
            a = p;
        }
        return V;
    }
    template<class X> double outer( const X &x, SI i ) const { return parent[ i ] < 0 ? x[ i ] : frame_weight( x, i, -1 ); }

    /// the lowest common aggregate of two seeds, `-1` when they are in two roots
    SI common( SI i, SI j ) const {
        if ( root_of[ i ] != root_of[ j ] ) return -1;
        for ( SI a = parent[ i ]; a >= 0; a = agg_parent[ a ] )
            for ( SI b = parent[ j ]; b >= 0; b = agg_parent[ b ] )
                if ( a == b ) return a;
        return -1;
    }

    /// the unknowns of weights `w` given seed by seed ( `groups.py`'s weights: the outer ones, and for duplicates their virtual
    /// ones ): the roots' outer weights from `w`, the virtual weights from the diagram's ( `precise` ) or read from `w`
    void unknowns_of( const std::vector<double> &w, std::vector<double> &x, bool precise ) const {
        x = w;
        if ( ! active ) return;
        for ( SI a = 0; a < m; ++a ) {
            for ( SI q = k_begin[ a ]; q < k_begin[ a + 1 ]; ++q ) {
                const SI node = kids[ q ], f = node_first( node );
                if ( f == agg_first[ a ] ) continue;
                if ( precise ) {                         // ( relative to the first child: the gauge of the aggregate )
                    SI first_kid = -1;
                    for ( SI r = k_begin[ a ]; r < k_begin[ a + 1 ]; ++r ) if ( node_first( kids[ r ] ) == agg_first[ a ] ) first_kid = kids[ r ];
                    auto v_in = [&]( SI nd ) { return nd < n ? sv_init[ nd ] : av_init[ nd - n ]; };
                    x[ f ] = v_in( node ) - v_in( first_kid );
                } else
                    x[ f ] = ( w[ f ] - w[ agg_first[ a ] ] ) / ( agg_scale[ a ] * agg_scale[ a ] );
            }
        }
    }
    /// ... and back: the weights seed by seed ( the outer weights, plus `s^2 v` for a duplicate: `groups.py`'s weights )
    void weights_of( const std::vector<double> &x, std::vector<double> &w ) const {
        w = x;
        if ( ! active ) return;
        for ( SI i = 0; i < n; ++i ) {
            if ( parent[ i ] < 0 ) continue;
            w[ i ] = outer( x, i );
            const SI p = parent[ i ];
            if ( agg_outer[ p ] == 0 ) w[ i ] += agg_scale[ p ] * agg_scale[ p ] * value( x, i );
        }
    }

    /// the facets of the members ( see `index_facets` )
    struct FacetIndex { std::vector<SI> begin, idx, frame, all; };   ///< ( `all`: the same facets, in the order of `fa` )

    /// THE FACETS IN CONTIGUOUS SLICES, one per worker of the pool: `f( t, b, e )` on `[ b, e )`. The loops below write only
    /// what is theirs ( an output slot per facet ): the result is the one of the sequential loop, whatever the number of threads
    static int facet_workers( SI nf ) { return nf < 65536 ? 1 : std::max( cpu_thread_pool().nb_workers(), 1 ); }
    template<class F> static void facet_slices( const std::vector<Facet> &fa, F &&f ) {
        const SI nf = SI( fa.size() );
        const int T = facet_workers( nf );
        auto slice = [&]( int t ) { f( t, nf * t / T, nf * ( t + 1 ) / T ); };
        if ( T == 1 ) slice( 0 ); else cpu_thread_pool().run_threads( T, slice );
    }

    void aggregated( const std::vector<Facet> &fa, std::vector<Facet> &out ) const { FacetIndex fx; index_facets( fa, fx ); aggregated( fa, fx, out ); }

    /// THE ROOT LEVEL: the facets between roots onto their first seeds, the members linked to theirs. In the order of `fa` ( the
    /// assembly is then the one of the sequential loop ), counted then written in parallel slices; the members' link weights from
    /// their facets alone ( `fx`, in the order of `fa` )
    void aggregated( const std::vector<Facet> &fa, const FacetIndex &fx, std::vector<Facet> &out ) const {
        const SI nf = SI( fa.size() );
        const int T = facet_workers( nf );
        std::vector<SI> cnt( T + 1, 0 );
        auto kept = [&]( const Facet &e ) { return root_of[ e.i ] != root_of[ e.j ]; };   // inside a root: its rows summed, it cancels
        facet_slices( fa, [&]( int t, SI b, SI e ) { SI c = 0; for ( SI k = b; k < e; ++k ) c += kept( fa[ k ] ); cnt[ t + 1 ] = c; } );
        for ( int t = 0; t < T; ++t ) cnt[ t + 1 ] += cnt[ t ];
        SI nb_links = 0;
        for ( SI i = 0; i < n; ++i ) nb_links += root_of[ i ] != i;
        out.resize( cnt[ T ] + 2 * nb_links );
        facet_slices( fa, [&]( int t, SI b, SI e ) {
            SI o = cnt[ t ];
            for ( SI k = b; k < e; ++k ) if ( kept( fa[ k ] ) ) out[ o++ ] = Facet{ root_of[ fa[ k ].i ], root_of[ fa[ k ].j ], cf( fa[ k ] ) };
        } );
        std::vector<SI> slot( n, -1 );                   // the roots that hold members: their sums of the facets out of them
        SI ns = 0;
        for ( SI i = 0; i < n; ++i ) if ( root_of[ i ] != i && slot[ root_of[ i ] ] < 0 ) slot[ root_of[ i ] ] = ns++;
        std::vector<double> sum( ns, 0.0 );
        for ( SI q : fx.all )
            if ( kept( fa[ q ] ) ) sum[ slot[ root_of[ fa[ q ].i ] ] ] += cf( fa[ q ] );
        SI o = cnt[ T ];
        for ( SI i = 0; i < n; ++i ) {
            if ( root_of[ i ] == i ) continue;
            const double s = sum[ slot[ root_of[ i ] ] ];
            const double c = s > 0 ? s : 1.0;
            out[ o++ ] = Facet{ i, root_of[ i ], c };
            out[ o++ ] = Facet{ root_of[ i ], i, c };
        }
    }

    /// `A x = b` for a small dense `k x k` ( row major ), partial pivoting; `false` if singular
    static bool dense_solve( std::vector<double> &A, std::vector<double> &b, SI k ) {
        for ( SI c = 0; c < k; ++c ) {
            SI p = c;
            for ( SI r = c + 1; r < k; ++r ) if ( std::fabs( A[ r * k + c ] ) > std::fabs( A[ p * k + c ] ) ) p = r;
            if ( ! ( std::fabs( A[ p * k + c ] ) > 0 ) ) return false;
            if ( p != c ) {
                for ( SI q = 0; q < k; ++q ) std::swap( A[ c * k + q ], A[ p * k + q ] );
                std::swap( b[ c ], b[ p ] );
            }
            for ( SI r = c + 1; r < k; ++r ) {
                const double f = A[ r * k + c ] / A[ c * k + c ];
                if ( f == 0 ) continue;
                for ( SI q = c; q < k; ++q ) A[ r * k + q ] -= f * A[ c * k + q ];
                b[ r ] -= f * b[ c ];
            }
        }
        for ( SI c = k - 1; c >= 0; --c ) {
            double s = b[ c ];
            for ( SI q = c + 1; q < k; ++q ) s -= A[ c * k + q ] * b[ q ];
            b[ c ] = s / A[ c * k + c ];
        }
        return true;
    }

    /// the facets of each seed in an aggregate ( `begin` / `idx`, CSR over the seeds ) and the frame of each of them ( `frame[ t ]`
    /// for the facet `idx[ t ]`; `-1`: two roots ). Only the members' facets: sized by them, not by all the facets of the diagram
    void index_facets( const std::vector<Facet> &fa, FacetIndex &fx ) const {
        fx.begin.assign( n + 1, 0 );
        for ( const Facet &e : fa ) if ( parent[ e.i ] >= 0 ) ++fx.begin[ e.i + 1 ];
        for ( SI i = 0; i < n; ++i ) fx.begin[ i + 1 ] += fx.begin[ i ];
        std::vector<SI> at( fx.begin.begin(), fx.begin.end() - 1 );
        fx.idx.resize( fx.begin[ n ] );
        fx.frame.resize( fx.begin[ n ] );
        fx.all.clear();
        fx.all.reserve( fx.begin[ n ] );
        for ( SI q = 0; q < SI( fa.size() ); ++q ) {
            if ( parent[ fa[ q ].i ] < 0 ) continue;
            fx.all.push_back( q );
            const SI t = at[ fa[ q ].i ]++;
            fx.idx[ t ] = q;
            fx.frame[ t ] = common( fa[ q ].i, fa[ q ].j );
        }
    }

    /// THE AGGREGATES' BLOCKS, top-down: for each aggregate, a correction of its children's virtual weights ( but the first )
    /// from the residual of their sums at the direction `d` -- the roots' slots of `d` set. `b`: the right-hand side ( read at
    /// the members ), `fa` every facet of the members ( both ways ). Returns the largest correction, in outer weights
    double blocks( const std::vector<Facet> &fa, const FacetIndex &fx, const std::vector<double> &b, std::vector<double> &d ) const {
        auto facet_flux = [&]( const Facet &e, SI frm ) { return cf( e ) * ( frame_weight( d, e.i, frm ) - frame_weight( d, e.j, frm ) ); };
        double change = 0;
        std::vector<double> J, r;
        for ( SI a = 0; a < m; ++a ) {
            const SI kb = k_begin[ a ], ke = k_begin[ a + 1 ];
            std::vector<SI> unk;                         // the children but the first
            for ( SI q = kb; q < ke; ++q ) if ( node_first( kids[ q ] ) != agg_first[ a ] ) unk.push_back( kids[ q ] );
            const SI k = SI( unk.size() );
            if ( k == 0 ) continue;
            auto rank_of_child = [&]( SI node ) -> SI {
                for ( SI u = 0; u < k; ++u ) if ( unk[ u ] == node ) return u;
                return -1;
            };
            auto child_of = [&]( SI i ) -> SI {          // the child of `a` holding seed `i` ( `i` below `a` )
                SI node = i;
                while ( node_parent( node ) != a ) node = n + node_parent( node );
                return node;
            };
            J.assign( size_t( k * k ), 0.0 );
            r.assign( k, 0.0 );
            const double oa = agg_outer[ a ];
            for ( SI q = b_begin[ a ]; q < b_begin[ a + 1 ]; ++q ) {
                const SI i = below[ q ];
                const SI u = rank_of_child( child_of( i ) );
                if ( u < 0 ) continue;                   // ( the first child: the gauge, no equation )
                r[ u ] += b[ i ];
                for ( SI t = fx.begin[ i ]; t < fx.begin[ i + 1 ]; ++t ) {
                    const SI qf = fx.idx[ t ];
                    const Facet &e = fa[ qf ];
                    const SI frm = fx.frame[ t ];
                    bool inside = false;                 // inside the same child: cancels in its sum
                    for ( SI c = frm; c >= 0; c = agg_parent[ c ] ) if ( c == a ) { inside = frm != a; break; }
                    if ( inside ) continue;
                    r[ u ] -= facet_flux( e, frm );
                    const double ec = cf( e );
                    if ( frm == a ) {                    // between two children of `a`, in its frame
                        J[ u * k + u ] += ec;
                        const SI v = rank_of_child( child_of( e.j ) );
                        if ( v >= 0 ) J[ u * k + v ] -= ec;
                    } else if ( oa > 0 ) {               // out of `a`: through its outer weight, `( o_a / s_parent )^2` per level up to the frame
                        double f = 1;
                        for ( SI c = a; c != frm; c = agg_parent[ c ] ) f *= agg_outer[ c ] / scale_of( agg_parent[ c ] );
                        J[ u * k + u ] += ec * f * f;
                    }
                }
            }
            if ( ! dense_solve( J, r, k ) )              // ( a child without facets: its weight is left as it is )
                continue;
            for ( SI u = 0; u < k; ++u ) {
                d[ node_first( unk[ u ] ) ] += r[ u ];
                change = std::max( change, std::fabs( r[ u ] ) * oa * oa );
            }
        }
        return change;
    }

    /// what the inner levels of `d` move of the roots' sums, through the facets between roots ( the members' outer weights
    /// differ from their root's by `o^2 v` ): `out[ root ] += c ( inner_i - inner_j )` for the facets of `fa` across two roots
    void inner_flux( const std::vector<Facet> &fa, const std::vector<double> &d, std::vector<double> &out ) const {
        out.assign( n, 0.0 );
        auto inner = [&]( SI i ) { return parent[ i ] < 0 ? 0.0 : outer( d, i ) - d[ root_of[ i ] ]; };
        for ( const Facet &e : fa )
            if ( root_of[ e.i ] != root_of[ e.j ] )
                out[ root_of[ e.i ] ] += e.c * ( inner( e.i ) - inner( e.j ) );
    }

    /// the outer weight of member `i` as slots: `W_i = sum coef x[ slot ]`
    void outer_expansion( SI i, std::vector<SI> &slots, std::vector<double> &coefs ) const {
        slots.clear(); coefs.clear();
        std::vector<SI> chain{ i };                      // the nodes from the seed up to its root
        for ( SI a = parent[ i ]; a >= 0; a = agg_parent[ a ] ) chain.push_back( n + a );
        double f = 1;
        for ( SI k = SI( chain.size() ) - 1; k >= 0; --k ) {
            const SI node = chain[ k ], p = node_parent( node ), fs = node_first( node );
            if ( ( p < 0 || fs != agg_first[ p ] ) && f != 0 ) { slots.push_back( fs ); coefs.push_back( f ); }
            if ( k > 0 ) {
                const SI a = node - n;
                const double r = agg_outer[ a ] / scale_of( agg_parent[ a ] );
                f *= r * r;
            }
        }
    }

    // ---------------------------------------------------------------------------------------------------------------------------
    // THE EXACT DIRECTION BY ELIMINATION ( the default; the sweeps below when a cluster is too large ). The block Gauss-Seidel
    // converges to the solution of the full system `J x = b` on all the slots; here that solution comes from ONE solve of the root
    // level: the inner slots `I` of each CLUSTER ( the trees whose members touch one another ) are eliminated, a dense block on
    // them, against the root slots `N` they touch ( the cluster's roots and the cells next to its members ):
    //
    //     S = J_NN - J_NI J_II^-1 J_IN,   b_N' = b_N - J_NI J_II^-1 b_I,   then   x_I = J_II^-1 ( b_I - J_IN x_N )
    //
    // `S` is the root-level laplacian but on the rows and columns of `N`: the Schur complement of a laplacian on a set of seeds is
    // a laplacian ( Kron reduction: the true weights of the members are a change of variables of the inner slots ), its couplings
    // stay positive. The entries come from the members' facets in their frames ( `frame_expansion` ), all of order one: nothing
    // cancels. The plain seed laplacian's assembly gives the rest, with the members' rows replaced ( `Laplacian::Merge` ): the
    // root level costs one assembly of the plain kind, one solve, and dense work in the size of the clusters.
    // ---------------------------------------------------------------------------------------------------------------------------
    SI max_inner = 256;                                  ///< inner slots of a cluster above which the sweeps take over
    SI max_border = 256;                                 ///< ... and root slots it touches ( `S` is dense on them )

    /// the slots of the frame weight of seed `i` in the frame of aggregate `F` ( `-1`: its outer weight ), with their coefficients
    /// ( `frame_weight` as a linear form; the gauges have no slot ), and `rows`: the slots of the equations a facet of `i` in the
    /// frame `F` enters ( the nodes of `i` below `F`, but the gauges; the root's row when `F = -1` )
    void frame_expansion( SI i, SI F, std::vector<SI> &slots, std::vector<double> &coefs, std::vector<SI> *rows ) const {
        slots.clear(); coefs.clear();
        if ( rows ) rows->clear();
        SI chain[ 64 ], nc = 0;                          // ( the nodes from the seed up to the child of `F` )
        for ( SI node = i; ; ) {
            chain[ nc++ ] = node;
            const SI p = node_parent( node );
            if ( p == F || p < 0 || nc == 64 ) break;
            node = n + p;
        }
        double f = 1;
        for ( SI k = nc - 1; k >= 0; --k ) {
            const SI node = chain[ k ], p = node_parent( node ), fs = node_first( node );
            if ( p < 0 || fs != agg_first[ p ] ) {
                if ( f != 0 ) { slots.push_back( fs ); coefs.push_back( f ); }
                if ( rows ) rows->push_back( fs );
            }
            if ( node >= n ) {
                const SI a = node - n;
                const double r = agg_outer[ a ] / scale_of( agg_parent[ a ] );
                f *= r * r;
            }
        }
    }

    /// `A X = B`, `A` dense `k x k`, `B` dense `k x m` ( row major ), partial pivoting; `false` if singular
    static bool dense_solve_multi( std::vector<double> &A, std::vector<double> &B, SI k, SI m ) {
        for ( SI c = 0; c < k; ++c ) {
            SI p = c;
            for ( SI r = c + 1; r < k; ++r ) if ( std::fabs( A[ r * k + c ] ) > std::fabs( A[ p * k + c ] ) ) p = r;
            if ( ! ( std::fabs( A[ p * k + c ] ) > 0 ) ) return false;
            if ( p != c ) {
                for ( SI q = 0; q < k; ++q ) std::swap( A[ c * k + q ], A[ p * k + q ] );
                for ( SI q = 0; q < m; ++q ) std::swap( B[ c * m + q ], B[ p * m + q ] );
            }
            for ( SI r = c + 1; r < k; ++r ) {
                const double f = A[ r * k + c ] / A[ c * k + c ];
                if ( f == 0 ) continue;
                for ( SI q = c; q < k; ++q ) A[ r * k + q ] -= f * A[ c * k + q ];
                for ( SI q = 0; q < m; ++q ) B[ r * m + q ] -= f * B[ c * m + q ];
            }
        }
        for ( SI c = k - 1; c >= 0; --c )
            for ( SI q = 0; q < m; ++q ) {
                double s = B[ c * m + q ];
                for ( SI r = c + 1; r < k; ++r ) s -= A[ c * k + r ] * B[ r * m + q ];
                B[ c * m + q ] = s / A[ c * k + c ];
            }
        return true;
    }

    /// one cluster, eliminated ( see above ): what it adds to the assembly ( `extra`, `merge_rows` ), to the root level's right-hand
    /// side ( `bR` ), and what the back substitution needs ( `Elim` )
    struct Elim {
        std::vector<SI>     inner, border;           ///< the slots of `I` ( the active ones ), of `N`
        std::vector<double> X, y;                    ///< `J_II^-1 J_IN` ( `|I| x |N|` ), `J_II^-1 b_I`
    };
    std::vector<SI> loc;                             ///< ( scratch, per seed: the local index in the cluster at hand, else -1 )

    /// `false` when the cluster is too large for a dense elimination ( the caller then takes the sweeps )
    bool eliminate( const std::vector<SI> &trees, const std::vector<Facet> &fa, const std::vector<SI> &mf, const std::vector<double> &b,
                    std::vector<double> &bR, std::vector<Facet> &extra, std::vector<Facet> &merge_rows, Elim &el ) {
        std::vector<SI> &lc = loc;
        el.inner.clear(); el.border.clear();
        // the slots: the inner ones, then the roots ( first the cluster's own, then the cells next to its members )
        for ( SI t : trees ) {
            const SI R = agg_first[ t ];
            for ( SI q = b_begin[ t ]; q < b_begin[ t + 1 ]; ++q ) if ( below[ q ] != R ) el.inner.push_back( below[ q ] );
            el.border.push_back( R );
        }
        const SI nR = SI( el.border.size() );
        for ( SI q : mf ) {
            const SI j = fa[ q ].j;
            if ( j < 0 || j >= n || parent[ j ] >= 0 || lc[ j ] == -2 ) continue;
            lc[ j ] = -2;
            el.border.push_back( j );
        }
        const SI nI = SI( el.inner.size() ), nN = SI( el.border.size() ), nT = nI + nN;
        auto reset = [&]() { for ( SI s : el.inner ) lc[ s ] = -1; for ( SI s : el.border ) lc[ s ] = -1; };
        if ( nI > max_inner || nN > max_border ) { reset(); return false; }
        for ( SI u = 0; u < nI; ++u ) lc[ el.inner[ u ] ] = u;
        for ( SI u = 0; u < nN; ++u ) lc[ el.border[ u ] ] = nI + u;

        // J ( rows: the equations of the slots; only the rows of `I` and of the cluster's roots in full, the columns of `I` for the
        // other cells ) and `b_I`
        std::vector<double> J( size_t( nT ) * nT, 0.0 ), bI( nI, 0.0 );
        std::vector<SI> si, sj, rows;
        std::vector<double> ci, cj;
        std::vector<std::pair<SI,double>> delta;
        for ( SI q : mf ) {
            const Facet &e = fa[ q ];
            if ( e.j < 0 || e.j >= n ) continue;
            const SI F = common( e.i, e.j );
            frame_expansion( e.i, F, si, ci, &rows );
            frame_expansion( e.j, F, sj, cj, nullptr );
            delta.clear();
            for ( size_t u = 0; u < si.size(); ++u ) delta.push_back( { lc[ si[ u ] ], ci[ u ] } );
            for ( size_t u = 0; u < sj.size(); ++u ) delta.push_back( { lc[ sj[ u ] ], -cj[ u ] } );
            const double ec = cf( e );
            for ( SI r : rows ) {
                double *Jr = J.data() + size_t( lc[ r ] ) * nT;
                for ( auto [ s, v ] : delta ) Jr[ s ] += ec * v;
            }
            if ( parent[ e.j ] < 0 ) {                   // a cell next to a member: its row's columns of `I` ( from this side )
                double *Jr = J.data() + size_t( lc[ e.j ] ) * nT;
                for ( auto [ s, v ] : delta ) if ( s < nI ) Jr[ s ] -= ec * v;
            }
        }
        for ( SI t : trees )
            for ( SI q = b_begin[ t ]; q < b_begin[ t + 1 ]; ++q ) {
                const SI i = below[ q ];
                frame_expansion( i, -1, si, ci, &rows );
                for ( SI r : rows ) if ( lc[ r ] < nI ) bI[ lc[ r ] ] += b[ i ];
            }

        // the inner block, without the slots that no facet reaches ( a child without facets: its weight is left as it is )
        std::vector<SI> act;
        for ( SI u = 0; u < nI; ++u ) if ( J[ size_t( u ) * nT + u ] != 0 ) act.push_back( u );
        const SI k = SI( act.size() ), mR = nN + 1;
        std::vector<double> A( size_t( k ) * k ), B( size_t( k ) * mR );
        for ( SI u = 0; u < k; ++u ) {
            for ( SI v = 0; v < k; ++v ) A[ size_t( u ) * k + v ] = J[ size_t( act[ u ] ) * nT + act[ v ] ];
            for ( SI v = 0; v < nN; ++v ) B[ size_t( u ) * mR + v ] = J[ size_t( act[ u ] ) * nT + nI + v ];
            B[ size_t( u ) * mR + nN ] = bI[ act[ u ] ];
        }
        if ( k && ! dense_solve_multi( A, B, k, mR ) ) { reset(); return false; }
        std::vector<SI> inner_act( k );
        for ( SI u = 0; u < k; ++u ) inner_act[ u ] = el.inner[ act[ u ] ];
        el.X.assign( size_t( k ) * nN, 0.0 );
        el.y.assign( k, 0.0 );
        for ( SI u = 0; u < k; ++u ) {
            for ( SI v = 0; v < nN; ++v ) el.X[ size_t( u ) * nN + v ] = B[ size_t( u ) * mR + v ];
            el.y[ u ] = B[ size_t( u ) * mR + nN ];
        }

        // C = J_NI X ( symmetric in exact arithmetic: made so ), and `J_NI y` off the right-hand side
        std::vector<double> C( size_t( nN ) * nN, 0.0 );
        for ( SI p = 0; p < nN; ++p ) {
            const double *Jp = J.data() + size_t( nI + p ) * nT;
            double cy = 0;
            for ( SI u = 0; u < k; ++u ) {
                const double jpu = Jp[ act[ u ] ];
                if ( jpu == 0 ) continue;
                cy += jpu * el.y[ u ];
                for ( SI v = 0; v < nN; ++v ) C[ size_t( p ) * nN + v ] += jpu * el.X[ size_t( u ) * nN + v ];
            }
            bR[ el.border[ p ] ] -= cy;
        }
        for ( SI p = 0; p < nN; ++p )
            for ( SI v = p + 1; v < nN; ++v ) {
                const double s = 0.5 * ( C[ size_t( p ) * nN + v ] + C[ size_t( v ) * nN + p ] );
                C[ size_t( p ) * nN + v ] = C[ size_t( v ) * nN + p ] = s;
            }

        // the assembly: the cluster's roots' rows in full ( `S`, plus the links of their members ), the cells' entries towards a
        // root rescaled to `S` ( `merge_rows` ), or added when they only come from the elimination, and the couplings it adds
        // between two cells
        for ( SI p = 0; p < nR; ++p ) {
            const SI R = el.border[ p ];
            const double *Jp = J.data() + size_t( nI + p ) * nT;
            for ( SI v = 0; v < nN; ++v ) {
                if ( v == p ) continue;
                const double c = -( Jp[ nI + v ] - C[ size_t( p ) * nN + v ] );
                if ( ! ( c > 0 ) ) continue;
                const SI t = el.border[ v ];
                extra.push_back( Facet{ R, t, c } );
                if ( v >= nR ) {
                    if ( Jp[ nI + v ] != 0 ) merge_rows.push_back( Facet{ t, R, c } );   // ( the cell's own entries, sent onto `R` )
                    else                     extra.push_back( Facet{ t, R, c } );
                }
            }
            const double lw = Jp[ nI + p ] > 0 ? Jp[ nI + p ] : 1.0;   // the members' links ( their rows: `x_m = x_R`, unused )
            const SI t = trees[ p ];
            for ( SI q = b_begin[ t ]; q < b_begin[ t + 1 ]; ++q ) {
                const SI mbr = below[ q ];
                if ( mbr == R ) continue;
                extra.push_back( Facet{ R, mbr, lw } );
                extra.push_back( Facet{ mbr, R, lw } );
            }
        }
        double cmax = 0;
        for ( SI p = 0; p < nR; ++p ) cmax = std::max( cmax, std::fabs( J[ size_t( nI + p ) * nT + nI + p ] ) );
        for ( SI p = nR; p < nN; ++p )
            for ( SI v = nR; v < nN; ++v ) {
                const double c = C[ size_t( p ) * nN + v ];
                if ( v != p && c > 1e-16 * cmax ) extra.push_back( Facet{ el.border[ p ], el.border[ v ], c } );
            }
        reset();
        el.inner = std::move( inner_act );
        return true;
    }

    /// the facets of the members ( indices in `fa`, in its order ), found in parallel slices
    void member_facets( const std::vector<Facet> &fa, std::vector<SI> &mf ) const {
        const SI nf = SI( fa.size() );
        const int T = facet_workers( nf );
        std::vector<std::vector<SI>> part( T );
        facet_slices( fa, [&]( int t, SI kb, SI ke ) {
            auto &v = part[ t ];
            SI last = -1;
            bool in = false;
            for ( SI k = kb; k < ke; ++k ) {
                const SI i = fa[ k ].i;
                if ( i != last ) { last = i; in = i >= 0 && i < n && parent[ i ] >= 0; }
                if ( in ) v.push_back( k );
            }
        } );
        mf.clear();
        for ( auto &v : part ) mf.insert( mf.end(), v.begin(), v.end() );
    }

    /// THE DIRECTION BY ELIMINATION ( see above ); `false` in `done` when a cluster is too large ( nothing written )
    bool direction_exact( const std::vector<Facet> &fa, const std::vector<double> &b, std::vector<double> &d, LinearSolver &lin,
                          double &t_asm, double &t_lin, double ( *clock )(), const std::vector<SI> *rank, Laplacian &L, bool &done ) {
        done = false;
        double t0 = clock();
        std::vector<SI> mf;
        member_facets( fa, mf );
        // the clusters: the trees whose members touch, joined
        std::vector<SI> uf( m );
        for ( SI a = 0; a < m; ++a ) uf[ a ] = a;
        auto find = [&]( SI a ) { while ( uf[ a ] != a ) a = uf[ a ] = uf[ uf[ a ] ]; return a; };
        for ( SI q : mf ) {
            const SI j = fa[ q ].j;
            if ( j < 0 || j >= n || parent[ j ] < 0 ) continue;
            const SI a = find( agg_root[ parent[ fa[ q ].i ] ] ), c = find( agg_root[ parent[ j ] ] );
            if ( a != c ) uf[ std::max( a, c ) ] = std::min( a, c );
        }
        std::vector<SI> cl_of( m, -1 ), cl_trees_b, cl_trees, cl_facets_b, cl_facets;
        SI nc = 0;
        for ( SI a = 0; a < m; ++a ) if ( agg_parent[ a ] < 0 && find( a ) == a ) cl_of[ a ] = nc++;
        cl_trees_b.assign( nc + 1, 0 );
        cl_facets_b.assign( nc + 1, 0 );
        for ( SI a = 0; a < m; ++a ) if ( agg_parent[ a ] < 0 ) ++cl_trees_b[ cl_of[ find( a ) ] + 1 ];
        for ( SI q : mf ) ++cl_facets_b[ cl_of[ find( agg_root[ parent[ fa[ q ].i ] ] ) ] + 1 ];
        for ( SI c = 0; c < nc; ++c ) { cl_trees_b[ c + 1 ] += cl_trees_b[ c ]; cl_facets_b[ c + 1 ] += cl_facets_b[ c ]; }
        cl_trees.resize( cl_trees_b[ nc ] );
        cl_facets.resize( cl_facets_b[ nc ] );
        {
            std::vector<SI> at( cl_trees_b.begin(), cl_trees_b.end() - 1 ), af( cl_facets_b.begin(), cl_facets_b.end() - 1 );
            for ( SI a = 0; a < m; ++a ) if ( agg_parent[ a ] < 0 ) cl_trees[ at[ cl_of[ find( a ) ] ]++ ] = a;
            for ( SI q : mf ) cl_facets[ af[ cl_of[ find( agg_root[ parent[ fa[ q ].i ] ] ) ] ]++ ] = q;
        }

        // the root level's right-hand side: the trees' sums on their roots
        std::vector<double> bR( b );
        for ( SI a = 0; a < m; ++a ) {
            if ( agg_parent[ a ] >= 0 ) continue;
            const SI R = agg_first[ a ];
            double s = 0;
            for ( SI q = b_begin[ a ]; q < b_begin[ a + 1 ]; ++q ) { s += b[ below[ q ] ]; bR[ below[ q ] ] = 0; }
            bR[ R ] = s;
        }
        if ( SI( loc.size() ) != n ) loc.assign( n, -1 );
        std::vector<Elim> els( nc );
        std::vector<Facet> extra, merge_rows;
        std::vector<SI> trees, facets;
        for ( SI c = 0; c < nc; ++c ) {
            trees.assign( cl_trees.begin() + cl_trees_b[ c ], cl_trees.begin() + cl_trees_b[ c + 1 ] );
            facets.assign( cl_facets.begin() + cl_facets_b[ c ], cl_facets.begin() + cl_facets_b[ c + 1 ] );
            if ( ! eliminate( trees, fa, facets, b, bR, extra, merge_rows, els[ c ] ) ) { t_asm += clock() - t0; return true; }
        }
        // the extra facets row by row ( the assembly reads them as runs ), in a fixed order
        std::stable_sort( extra.begin(), extra.end(), []( const Facet &x, const Facet &y ) { return x.i < y.i; } );
        Laplacian::Merge mg;
        mg.skip = skip.data();
        mg.extra = &extra;
        mg.col_to = root_of.data();
        mg.rows = &merge_rows;
        if ( og && ! pseudo.empty() ) { mg.scale = &scale_pseudo_rows; mg.scale_ctx = this; fa_src = fa.data(); }
        if ( ! reuse_L ) L.assemble( n, fa, rank, true, &mg );
        L.roots = true;
        t_asm += clock() - t0;

        t0 = clock();
        std::vector<double> x;
        lin.floor = floor_next;
        const bool solved = lin.solves( L, bR, x );
        lin.floor = 0;
        if ( ! solved ) return false;
        t_lin += clock() - t0;
        // the root slots from the solve, the inner ones by back substitution
        d.assign( n, 0.0 );
        for ( SI i = 0; i < n; ++i ) if ( root_slot[ i ] ) d[ i ] = x[ i ];
        for ( const Elim &el : els ) {
            const SI k = SI( el.inner.size() ), nN = SI( el.border.size() );
            for ( SI u = 0; u < k; ++u ) {
                double s = el.y[ u ];
                for ( SI v = 0; v < nN; ++v ) s -= el.X[ size_t( u ) * nN + v ] * x[ el.border[ v ] ];
                d[ el.inner[ u ] ] = s;
            }
        }
        ++nb_sweeps;
        done = true;
        return true;
    }
    std::vector<char> skip;                          ///< ( per seed: a member, whose row the elimination writes )

    /// THE NEWTON DIRECTION `d` ( `J d = b` ) from the facets `fa` of the current diagram ( each coefficient with respect to the
    /// weights in the frame of the lowest common aggregate of its two seeds, `diagram::group_distance2` ) and the right-hand side
    /// `b` ( summing to zero ): by elimination when the aggregates are coupled and every cluster small enough, else the sweeps
    /// `rank`: the tree ranks of the seeds when the solver wants its laplacian by rank ( `LinearSolver::wants_rank`: the multigrid
    /// then neither copies nor renumbers it at each solve, and the symmetrization reads neighbouring rows )
    /// `storage`: a laplacian whose arrays the root level's is assembled into ( the caller's, kept from one iteration to the next:
    /// no reallocation, and no second one beside it -- `Newton.h` reassembles the seed level there for the crossings )
    bool direction( const std::vector<Facet> &fa, const std::vector<double> &b, std::vector<double> &d, LinearSolver &lin,
                    double &t_asm, double &t_lin, double ( *clock )(), const std::vector<SI> *rank = nullptr, Laplacian *storage = nullptr ) {
        if ( lview ) {                                   // ( large trees dissolved: the view solves, see `make_linear_view` )
            // LOOSE SOLVES OF THE VIEW, REFINED ON THE EXACT RESIDUAL. In true weights, the facets inside a chain `1e-9` apart weigh
            // `1e6` times the others: the multigrid's CG then stalled on some solves ( 20000 iterations, a chain of 1e4: 100k in all,
            // t_lin 75 s against 0.5 s now ), though the exact residual was already down; and its relative residual, which
            // the outer weights dominate, left the differences inside a chain to a few percent ( 28 Newton iterations and 125
            // diagrams instead of 17 and 44 ). So each solve of the view stops at `view_rtol`, and the residual of the direction,
            // exact in the frames ( `seed_residual` ), is solved again -- the same matrix, its hierarchy kept -- until it is under
            // `view_tol` relatively to `b`
            lview->og = this;
            struct Reset { GroupStructure &v; LinearSolver &l; double rt; int mi; ~Reset() { v.og = nullptr; v.floor_next = 0; v.reuse_L = false; l.rel_tol = rt; l.max_iter = mi; } }
                reset{ *lview, lin, lin.rel_tol, lin.max_iter };
            Laplacian own;
            Laplacian *Ls = storage ? storage : &own;
            std::vector<double> dv, dc, r( b );
            auto norm = [&]( const std::vector<double> &v ) { double q = 0; for ( double x : v ) q += x * x; return std::sqrt( q ); };
            const double nb = norm( b );
            const int s0 = lview->nb_sweeps;
            d.assign( n, 0.0 );
            lin.rel_tol = view_rtol;
            lin.max_iter = view_max_iter;
            for ( int k = 0; k <= view_refine; ++k ) {
                lview->floor_next = k ? 1e-300 : 0;      // ( a correction: the same matrix, its hierarchy kept, out of the recycled subspace )
                lview->reuse_L = k > 0;
                if ( ! lview->direction( fa, r, dv, lin, t_asm, t_lin, clock, rank, Ls ) ) return false;
                from_view( dv, dc );
                for ( SI i = 0; i < n; ++i ) d[ i ] += dc[ i ];
                const double t0 = clock();
                seed_residual( fa, b, d, r );
                t_asm += clock() - t0;
                ++nb_refines;
                // ( the inner slots of the dissolved aggregates: their correction against their size -- the residual, which the
                //   outer weights dominate, does not see them )
                double ci = 0, di = 0;
                for ( SI a = 0; a < m; ++a ) {
                    if ( ! dissolved[ a ] ) continue;
                    for ( SI q = k_begin[ a ]; q < k_begin[ a + 1 ]; ++q ) {
                        const SI f = node_first( kids[ q ] );
                        if ( f == agg_first[ a ] ) continue;
                        ci = std::max( ci, std::fabs( dc[ f ] ) );
                        di = std::max( di, std::fabs( d[ f ] ) );
                    }
                }
                if ( ! ( norm( r ) > view_tol * nb ) && ! ( ci > view_tol * di ) ) break;
            }
            nb_sweeps += lview->nb_sweeps - s0;
            return true;
        }
        Laplacian own;
        Laplacian &L = storage ? *storage : own;
        if ( ( coupled || ! pseudo.empty() ) && exact ) {
            bool done = false;
            if ( ! direction_exact( fa, b, d, lin, t_asm, t_lin, clock, rank, L, done ) ) return false;
            if ( done ) return true;
        }
        return direction_sweeps( fa, b, d, lin, t_asm, t_lin, clock, rank, L );
    }

    /// THE SWEEPS ( block Gauss-Seidel, see the head of the file ): without coupling ( exact duplicates only ) one is exact; with,
    /// the fallback of the elimination when a cluster is too large
    bool direction_sweeps( const std::vector<Facet> &fa, const std::vector<double> &b, std::vector<double> &d, LinearSolver &lin,
                           double &t_asm, double &t_lin, double ( *clock )(), const std::vector<SI> *rank, Laplacian &L ) {
        double t0 = clock();
        FacetIndex fx;
        index_facets( fa, fx );
        std::vector<Facet> fa_agg;
        aggregated( fa, fx, fa_agg );
        L.assemble( n, fa_agg, rank );
        L.roots = true;
        t_asm += clock() - t0;

        auto facet_flux = [&]( const Facet &e, SI frm ) { return cf( e ) * ( frame_weight( d, e.i, frm ) - frame_weight( d, e.j, frm ) ); };
        std::vector<double> bR( n ), dX, flux;
        d.assign( n, 0.0 );
        const int max_sweeps = coupled ? sweeps : 1;
        // THE FLOOR OF THE CORRECTIONS: the root solve of a later sweep stops at the residual the first one reached, not at
        // the solver's tolerance relatively to its own ( tiny ) right-hand side -- which redid the whole solve each sweep, to six
        // more digits than the direction has elsewhere ( uniform 2D, one pair merged in 1e5 seeds: 524 iterations of CG against
        // 161; 1e7 seeds: 1134 )
        struct Floor { LinearSolver &lin; ~Floor() { lin.floor = 0; } } floor_reset{ lin };
        lin.floor = 0;
        for ( int sweep = 0; sweep < max_sweeps; ++sweep ) {
            double change = 0, size = 0;                 // ( the corrections and the direction, in outer weights: the stopping test )
            // ---- the root level: a correction of the roots' outer weights
            std::fill( bR.begin(), bR.end(), 0.0 );
            for ( SI i = 0; i < n; ++i ) bR[ root_of[ i ] ] += b[ i ];
            if ( sweep > 0 ) {
                // the fluxes across roots at `d`: computed in parallel slices ( the frames' walks, the gathers ), then summed onto the
                // roots in the order of `fa` ( the sums of the sequential loop, bit for bit )
                flux.resize( fa.size() );
                facet_slices( fa, [&]( int, SI kb, SI ke ) {
                    for ( SI k = kb; k < ke; ++k ) flux[ k ] = root_of[ fa[ k ].i ] != root_of[ fa[ k ].j ] ? facet_flux( fa[ k ], -1 ) : 0.0;
                } );
                for ( SI k = 0; k < SI( fa.size() ); ++k ) bR[ root_of[ fa[ k ].i ] ] -= flux[ k ];
            }
            t0 = clock();
            if ( ! lin.solves( L, bR, dX ) ) return false;
            t_lin += clock() - t0;
            if ( sweep == 0 ) lin.floor = lin.last_residual;
            for ( SI i = 0; i < n; ++i ) if ( root_slot[ i ] ) {
                d[ i ] += dX[ i ];
                change = std::max( change, std::fabs( dX[ i ] ) );
                size = std::max( size, std::fabs( d[ i ] ) );
            }
            ++nb_sweeps;
            // ---- the aggregates, top-down: a correction of their children's virtual weights
            change = std::max( change, blocks( fa, fx, b, d ) );
            if ( sweep > 0 && ! ( change > sweep_rtol * size ) ) break;
        }
        return true;
    }
};

} // namespace sdotplan
} // namespace sdot
