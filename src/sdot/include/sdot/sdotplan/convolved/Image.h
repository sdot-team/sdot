#pragma once

// `Convolved` of an image ( see `sdotplan/Convolved.h` ). Included at the end of `Image.h`.
#include <loom/support/algorithms/CartesianIndices.h>
#include <algorithm>
#include <cmath>
#include <numbers>
#include <optional>
#include <vector>
#include "../Convolved.h"
#include "../spread/EmptyCells.h"
#include "../../grid/BlurValues.h"

namespace sdot {
namespace sdotplan {

/// PERIODICITY ( `Convolved<PeriodicDist>`, `convolved/Periodic.h` ): `wrap[ a ]` for each axis `a` whose side `E[ a ]` ( `x = origin
/// + F^T t`: the row `a` of the frame times the extent of the knots ) is, up to its sign, the shift of a translation of the group
/// ( `shifts [ nb_images, D ]`, `linear` absent or the identity on that image ). The blur of an image is then periodic along `a`, for
/// every degree
template<int D>
void periodic_axes( const double ( &E )[ D ][ D ], const auto &shifts, const auto &linear, bool ( &wrap )[ D ] ) {
    const SI nb = SI( shifts.shape( 0 ) );
    for ( SI t = 0; t < nb; ++t ) {
        if constexpr ( DECAYED_TYPE_OF( linear )::is_valid ) {
            bool identity = true;
            for ( int r = 0; r < D; ++r )
                for ( int c = 0; c < D; ++c )
                    identity &= std::abs( double( linear( t, r, c ) ) - ( r == c ) ) <= 1e-12;
            if ( ! identity ) continue;
        }
        for ( int a = 0; a < D; ++a ) {
            double len2 = 0, dp = 0, dm = 0;
            for ( int c = 0; c < D; ++c ) {
                const double sh = double( shifts( t, c ) );
                len2 += E[ a ][ c ] * E[ a ][ c ];
                dp += ( sh - E[ a ][ c ] ) * ( sh - E[ a ][ c ] );
                dm += ( sh + E[ a ][ c ] ) * ( sh + E[ a ][ c ] );
            }
            if ( len2 > 0 && std::min( dp, dm ) <= 1e-18 * len2 )
                wrap[ a ] = true;
        }
    }
}

/// an image: its blurred values, in a buffer of our own ( a polynomial image: not yet, the primary template )
template<class... T> requires ( ! Image<T...>::is_polynomial )
struct Convolved<Image<T...>> {
    using Dist = Image<T...>;
    using TF = typename Dist::TF;
    static constexpr int D = Dist::ct_dim;
    const Dist &dist;
    std::vector<double> src, buf, tmp;                   ///< the values, flattened ( C order )
    std::vector<TF> out, floored_out;
    std::optional<Dist> current, ramped_, floored_;     ///< ( the last two: kept beside `current`, which the matrix's densities overwrite )
    static constexpr bool possible = true;
    /// the axes blurred AROUND ( a wrapped filter, no border ): those along which a periodicity repeats the image by its whole side
    /// ( `wrap_axes`, from `Convolved<PeriodicDist>`, `convolved/Periodic.h` ) -- the blur of a periodic image is then periodic too,
    /// and tends to the constant of the torus
    bool wrap[ D ] = {};

    Convolved( const Dist &dist ) : dist( dist ) {
        auto shape = dist.values.shape();
        CartesianIndices<DECAYED_TYPE_OF( shape )> cells{ shape };
        src.resize( PI( cells.size() ) );
        for ( PI flat = 0; flat < PI( cells.size() ); ++flat )
            // `cells[ flat ]` is a `Coords` ( NAMED coordinates ), and a tensor accepts
            // one directly -- no need to unpack it into positional integers any more
            src[ flat ] = double( dist.values( cells[ flat ] ) );
    }

    /// the grid step along axis `a` ( the length of `frame( a )` times the mean spacing of the knots ),
    /// and the smallest of them
    double step( int a ) const {
        return dist.with_defaults( [&]( auto &&img ) {       // `frame` / `knots` may be absent: their defaults
            double l2 = 0;
            for ( int c = 0; c < D; ++c ) { const double f = double( img.frame( a, c ) ); l2 += f * f; }
            const SI nb = SI( img.values.shape( a ) );
            const double extent = double( img.knots( a, nb ) ) - double( img.knots( a, 0 ) );
            return std::sqrt( l2 ) * extent / std::max<SI>( nb, 1 );
        } );
    }
    double min_scale( double ) const {
        double r = step( 0 );
        for ( int a = 1; a < D; ++a ) r = std::min( r, step( a ) );
        return r / 4;
    }

    /// the smallest pixel
    double pixel() const { return 4 * min_scale( 0 ); }

    /// PERIODICITY: the axes that wrap ( `periodic_axes` )
    void wrap_axes( const auto &shifts, const auto &linear ) {
        double E[ D ][ D ];
        dist.with_defaults( [&]( auto &&img ) {
            for ( int a = 0; a < D; ++a ) {
                const double extent = double( img.knots( a, img.nb_pixels( a ) ) ) - double( img.knots( a, 0 ) );
                for ( int c = 0; c < D; ++c ) E[ a ][ c ] = double( img.frame( a, c ) ) * extent;
            }
            return 0;
        } );
        periodic_axes<D>( E, shifts, linear, wrap );
    }

    /// the image blurred at `s` ( `B_s` ), its jumps turned into ramps of half-width `eps` ( `R_eps`, `Image.h`: `ramp` ) -- the
    /// two parameters of the jump continuation ( `Solve.h`, the surprise )
    const Dist &at( double s, double eps ) {
        if ( s > 0 ) {
            at( s );
            current->ramp = TF( eps );
            return *current;
        }
        if ( ! ( eps > 0 ) ) return dist;
        current.emplace( dist );
        current->ramp = TF( eps );
        return *current;
    }

    const Dist &at( double s ) {
        if ( s <= 0 ) return dist;
        // the separable filter: along each axis, a Gaussian of standard deviation `s / step` in pixels,
        // truncated at four standard deviations and renormalized cell by cell ( the border )
        buf = src;
        SI shape[ D ], stride[ D ];
        SI total = 1;
        for ( int a = D - 1; a >= 0; --a ) { shape[ a ] = SI( dist.values.shape( a ) ); stride[ a ] = total; total *= shape[ a ]; }
        for ( int a = 0; a < D; ++a ) {
            const double sp = s / step( a );
            if ( ! ( sp > 1e-3 ) ) continue;
            // ( wrapped: the kernel goes around the torus, up to twice -- wider, the blur is the constant up to `exp( -2 / sp^2... )` )
            const SI r = std::min<SI>( SI( std::ceil( 4 * sp ) ), wrap[ a ] ? 2 * shape[ a ] : shape[ a ] );
            std::vector<double> ker( 2 * r + 1 );
            for ( SI k = -r; k <= r; ++k ) ker[ k + r ] = std::exp( -0.5 * double( k * k ) / ( sp * sp ) );
            tmp.assign( PI( total ), 0.0 );
            for ( SI flat = 0; flat < total; ++flat ) {
                const SI i = ( flat / stride[ a ] ) % shape[ a ];
                double sum = 0, wsum = 0;
                if ( wrap[ a ] ) {
                    for ( SI k = -r; k <= r; ++k ) {
                        const SI j = ( ( i + k ) % shape[ a ] + shape[ a ] ) % shape[ a ];
                        sum += ker[ k + r ] * buf[ flat + ( j - i ) * stride[ a ] ];
                        wsum += ker[ k + r ];
                    }
                    tmp[ flat ] = sum / wsum;
                    continue;
                }
                const SI lo = std::max<SI>( -r, -i ), hi = std::min<SI>( r, shape[ a ] - 1 - i );
                for ( SI k = lo; k <= hi; ++k ) { sum += ker[ k + r ] * buf[ flat + k * stride[ a ] ]; wsum += ker[ k + r ]; }
                tmp[ flat ] = sum / wsum;
            }
            buf.swap( tmp );
        }
        return with_values( buf );
    }

    /// THE THREE DENSITIES OF `spread/SpreadNewton.h` ( 2D ): the image itself, the image blurred at `s` plus `floor` times its mean
    /// ( box filters: the cost does not depend on `s` ), and the uniform density of the same mean. `side`: the largest side of the image
    static constexpr bool can_spread = D == 2;
    const Dist &exact() const { return dist; }
    /// `at_least_exact`: never under the image itself ( the narrow peaks that the blur flattens stay seen )
    const Dist &spread( double s, double floor, bool at_least_exact = false ) requires ( can_spread ) {
        buf = src;
        if ( s > 0 )
            grid::blur_image_values( buf.data(), int( dist.values.shape( 0 ) ), int( dist.values.shape( 1 ) ), s / step( 0 ), s / step( 1 ) );
        const double low = floor * mean();
        for ( double &v : buf ) v += low;
        if ( at_least_exact )
            for ( PI k = 0; k < buf.size(); ++k ) buf[ k ] = std::max( buf[ k ], src[ k ] );
        return with_values( buf );
    }
    /// EXPERIMENT: the image with its jumps turned into ramps of half-width `eps` ( `p / 2`: the P1 interpolation of the pixel centres )
    const Dist &ramped( double eps ) requires ( can_spread ) {
        if ( ! ramped_ ) { ramped_.emplace( dist ); ramped_->ramp = TF( eps ); }
        return *ramped_;
    }
    /// EXPERIMENT: the image plus `floor` times its mean, what judges how far a step may go ( `SpreadOptions::keep_floor` )
    const Dist &floored( double floor ) requires ( can_spread ) {
        if ( ! floored_ ) {
            const double low = floor * mean();
            floored_out.resize( src.size() );
            for ( PI k = 0; k < src.size(); ++k ) floored_out[ k ] = TF( src[ k ] + low );
            floored_.emplace( with_buffer( floored_out ) );
        }
        return *floored_;
    }
    const Dist &uniform() requires ( can_spread ) {
        buf.assign( src.size(), mean() );
        return with_values( buf );
    }
    /// the centres of the pixels that hold more than `threshold` times the mean, a row per index along the first axis
    SupportRows support( double threshold = 1e-3 ) const requires ( can_spread ) {
        SupportRows res;
        const SI nx = SI( dist.values.shape( 0 ) ), ny = SI( dist.values.shape( 1 ) );
        const double low = threshold * mean();
        dist.with_defaults( [&]( auto &&img ) {
            auto centre = [&]( int a, SI k ) { return 0.5 * ( double( img.knots( a, k ) ) + double( img.knots( a, k + 1 ) ) ); };
            for ( SI i = 0; i < nx; ++i ) {
                for ( SI j = 0; j < ny; ++j ) {
                    if ( ! ( src[ PI( i * ny + j ) ] > low ) ) continue;
                    const double s = centre( 0, i ), t = centre( 1, j );
                    res.x.push_back( double( img.origin( 0 ) ) + s * double( img.frame( 0, 0 ) ) + t * double( img.frame( 1, 0 ) ) );
                    res.y.push_back( double( img.origin( 1 ) ) + s * double( img.frame( 0, 1 ) ) + t * double( img.frame( 1, 1 ) ) );
                    res.mass.push_back( src[ PI( i * ny + j ) ] * pixel_area( img, i, j ) );
                }
                res.begin.push_back( SI( res.x.size() ) );
            }
            return 0;
        } );
        return res;
    }
    /// the area of pixel `( i, j )` ( 2D )
    static double pixel_area( const auto &img, SI i, SI j ) {
        const double det = std::abs( double( img.frame( 0, 0 ) ) * double( img.frame( 1, 1 ) ) - double( img.frame( 0, 1 ) ) * double( img.frame( 1, 0 ) ) );
        return det * ( double( img.knots( 0, i + 1 ) ) - double( img.knots( 0, i ) ) ) * ( double( img.knots( 1, j + 1 ) ) - double( img.knots( 1, j ) ) );
    }
    double mean() const {
        double s = 0;
        for ( double v : src ) s += v;
        return s / double( std::max<PI>( src.size(), 1 ) );
    }
    double side() const {
        double r = 0;
        for ( int a = 0; a < D; ++a ) r = std::max( r, step( a ) * double( dist.values.shape( a ) ) );
        return r;
    }

private:
    /// the image with other values ( C order ), in a buffer of our own
    const Dist &with_values( const std::vector<double> &v ) {
        out.assign( v.begin(), v.end() );
        current.emplace( with_buffer( out ) );
        return *current;
    }

    /// the image whose values are `values` ( C order, kept alive by the caller )
    Dist with_buffer( std::vector<TF> &values ) const {
        using V = DECAYED_TYPE_OF( dist.values );
        auto view = tensor_view<typename V::MemorySpace>( values.data(), dist.values.shape(), typename V::AxisNames{} );
        return Dist{ dist.target_mass, dist.nb_dims, dist.shape, view, dist.origin, dist.frame, dist.knots,
                     dist.current_mass, dist.nb_cells_cum, dist.cell_cum_mass, dist.nb_coeffs, dist.coeffs };
    }
};


/// A POLYNOMIAL image ( `degree = P > 0` ) at width `s`: a COARSER grid, of step about `s / 2`, whose Bernstein coefficients are the
/// blurred density at their Greville points ( the Bernstein-Schoenberg operator: positive, exact on the affine functions ), so
///
///     rho_s = sum_{ K, i } ( g_s * rho )( x_{ K, i } ) B_{ K, i },        x_{ K, i } = knot_K + i / P ( knot_{ K + 1 } - knot_K ),
///
/// then rescaled to the mass of the image. The blur is separable on the grid: along each axis, `g_s * rho` at a point is a linear
/// form of the coefficients of the pixels within `6 s` of it ( `axis_rows`, Gauss-Legendre on each pixel, the kernel renormalized
/// by its part inside the box, as for a constant image ), applied axis by axis. Fewer pixels at large `s`: the sweeps of the first
/// stages are cheap. The coarse knots are knots of the image ( one in `f` ), so the box is the same; the stage has the C++ type of
/// the image ( its `coeffs` and `knots` are views on buffers of our own -- hence the knots that a polynomial image always carries,
/// `distributions/Image.py` ).
///
/// PERIODIC along an axis ( `wrap_axes`, from `Convolved<PeriodicDist>` ): the kernel goes AROUND, over the copies of the pixels
/// by the period, and is normalized on the whole line ( no border ): the blur is periodic, and tends to the constant of the torus.
template<class... T> requires ( Image<T...>::is_polynomial )
struct Convolved<Image<T...>> {
    using Dist = Image<T...>;
    using TF = typename Dist::TF;
    static constexpr int D = Dist::ct_dim;
    static constexpr int P = Dist::degree;
    static constexpr int Q = P + 1;                      ///< coefficients per pixel and per axis
    static constexpr bool possible = true;

    const Dist &dist;
    std::vector<double> src;                             ///< the coefficients, interleaved: `[ n_0 Q, ..., n_{ D - 1 } Q ]`, C order
    std::vector<double> buf, tmp;
    std::vector<TF> out;
    using KF = typename DECAYED_TYPE_OF( dist.knots )::TF;
    std::vector<KF> knots_out;
    std::optional<Dist> current;
    SI n[ D ];                                           ///< the pixels of the image along each axis
    std::vector<double> knots[ D ];                      ///< its knots
    bool wrap[ D ] = {};                                 ///< the axes blurred around ( `wrap_axes` )

    Convolved( const Dist &dist ) : dist( dist ) {
        SI total = 1;
        for ( int a = 0; a < D; ++a ) {
            n[ a ] = dist.nb_pixels( a );
            total *= n[ a ] * Q;
            knots[ a ].resize( n[ a ] + 1 );
            for ( SI k = 0; k <= n[ a ]; ++k )
                knots[ a ][ k ] = double( dist.knots( a, k ) );
        }
        src.resize( PI( total ) );
        auto shape = dist.coeffs.shape();
        CartesianIndices<DECAYED_TYPE_OF( shape )> cells{ shape };
        for ( PI flat = 0; flat < PI( cells.size() ); ++flat )
            cells[ flat ].values.apply_values( [&]( auto ...i ) {
                const SI idx[] = { SI( i )... };          // the pixel, then the flat Bernstein index ( the first axis the slowest )
                SI al[ D ], rem = idx[ D ];
                for ( int a = D - 1; a >= 0; --a ) { al[ a ] = rem % Q; rem /= Q; }
                SI pos = 0;
                for ( int a = 0; a < D; ++a )
                    pos = pos * ( n[ a ] * Q ) + idx[ a ] * Q + al[ a ];
                src[ PI( pos ) ] = double( dist.coeffs( i... ) );
            } );
    }

    /// the length of a grid unit along axis `a` ( the row `a` of the frame )
    double unit( int a ) const {
        double l2 = 0;
        for ( int c = 0; c < D; ++c ) { const double f = double( dist.frame( a, c ) ); l2 += f * f; }
        return std::sqrt( l2 );
    }
    double step( int a ) const { return unit( a ) * ( knots[ a ][ n[ a ] ] - knots[ a ][ 0 ] ) / std::max<SI>( n[ a ], 1 ); }
    double min_scale( double ) const {
        double r = step( 0 );
        for ( int a = 1; a < D; ++a ) r = std::min( r, step( a ) );
        return r / 4;
    }

    /// PERIODICITY: the axes that wrap ( `periodic_axes` )
    void wrap_axes( const auto &shifts, const auto &linear ) {
        double E[ D ][ D ];
        for ( int a = 0; a < D; ++a )
            for ( int c = 0; c < D; ++c )
                E[ a ][ c ] = double( dist.frame( a, c ) ) * ( knots[ a ][ n[ a ] ] - knots[ a ][ 0 ] );
        periodic_axes<D>( E, shifts, linear, wrap );
    }

    static double bern( int i, double t ) {
        double r = 1;
        for ( int k = 1; k <= i; ++k ) r = r * double( P - k + 1 ) / k;
        return r * std::pow( t, i ) * std::pow( 1 - t, P - i );
    }

    /// Gauss-Legendre on `[ 0, 1 ]`, `m` nodes
    static void gauss_legendre( int m, std::vector<double> &x, std::vector<double> &w ) {
        x.resize( m ); w.resize( m );
        for ( int i = 0; i < m; ++i ) {
            double z = std::cos( std::numbers::pi * ( i + 0.75 ) / ( m + 0.5 ) ), dp = 0;
            for ( int it = 0; it < 100; ++it ) {
                double p0 = 1, p1 = z;
                for ( int k = 2; k <= m; ++k ) { const double p2 = ( ( 2 * k - 1 ) * z * p1 - ( k - 1 ) * p0 ) / k; p0 = p1; p1 = p2; }
                dp = m * ( z * p1 - p0 ) / ( z * z - 1 );
                const double dz = p1 / dp;
                z -= dz;
                if ( std::abs( dz ) < 1e-15 ) break;
            }
            x[ i ] = ( 1 - z ) / 2;
            w[ i ] = 1 / ( ( 1 - z * z ) * dp * dp );
        }
    }

    /// the rows of axis `a`: for each coarse point `( K, i )`, the weights of the fine `( k, j )`, columns `cols` and weights `vals`
    /// from `off[ row ]`. A wrapped axis sums the copies of each pixel by the period ( copy `q` of pixel `k`: the column of `k` )
    struct Rows { std::vector<SI> off, cols; std::vector<double> vals; };
    Rows axis_rows( int a, double sig, const std::vector<double> &kc ) const {
        Rows r;
        const SI m = SI( kc.size() ) - 1;
        const auto &kf = knots[ a ];
        std::vector<double> gx, gw;
        gauss_legendre( P + 16, gx, gw );
        const double lo = kf[ 0 ], hi = kf[ n[ a ] ], period = hi - lo;
        std::vector<double> acc( PI( n[ a ] * Q ), 0.0 );
        std::vector<char> seen( PI( n[ a ] ), 0 );
        std::vector<SI> touched;                         ///< the pixels of the row ( a few: the scratch is cleared by them )
        r.off.push_back( 0 );
        for ( SI K = 0; K < m; ++K )
            for ( int i = 0; i <= P; ++i ) {
                const double x = kc[ K ] + double( i ) / P * ( kc[ K + 1 ] - kc[ K ] );
                touched.clear();
                // the pixels within `6 sig` ( wrapped: of each copy by the period that meets `[ x - 6 sig, x + 6 sig ]` )
                const SI q0 = wrap[ a ] ? SI( std::floor( ( x - 6 * sig - lo ) / period ) ) : 0;
                const SI q1 = wrap[ a ] ? SI( std::floor( ( x + 6 * sig - lo ) / period ) ) : 0;
                for ( SI q = q0; q <= q1; ++q ) {
                    const double xs = x - double( q ) * period;           // ( `x` against the copy `q`: the pixels as they are )
                    const SI k0 = SI( std::upper_bound( kf.begin(), kf.end(), xs - 6 * sig ) - kf.begin() ) - 1;
                    const SI k1 = SI( std::upper_bound( kf.begin(), kf.end(), xs + 6 * sig ) - kf.begin() );
                    const SI b = std::max<SI>( k0, 0 ), e = std::min<SI>( k1, n[ a ] );
                    for ( SI k = b; k < e; ++k ) {
                        if ( ! seen[ PI( k ) ] ) { seen[ PI( k ) ] = 1; touched.push_back( k ); }
                        const double w = kf[ k + 1 ] - kf[ k ];
                        for ( PI g = 0; g < gx.size(); ++g ) {
                            const double y = kf[ k ] + gx[ g ] * w, u = ( xs - y ) / sig;
                            const double kern = gw[ g ] * w * std::exp( -0.5 * u * u );
                            for ( int j = 0; j <= P; ++j )
                                acc[ PI( k * Q + j ) ] += kern * bern( j, gx[ g ] );
                        }
                    }
                }
                // the kernel renormalized by its part inside the box ( the border: a constant stays a constant ), or on the whole line
                // when the axis wraps
                const double z = wrap[ a ] ? 2.0 : std::erf( ( hi - x ) / ( sig * std::numbers::sqrt2 ) ) - std::erf( ( lo - x ) / ( sig * std::numbers::sqrt2 ) );
                const double norm = z > 0 ? 2 / ( z * sig * std::sqrt( 2 * std::numbers::pi ) ) : 0;
                std::sort( touched.begin(), touched.end() );
                for ( SI k : touched ) {
                    seen[ PI( k ) ] = 0;
                    for ( int j = 0; j <= P; ++j ) {
                        const PI c = PI( k * Q + j );
                        r.cols.push_back( SI( c ) );
                        r.vals.push_back( acc[ c ] * norm );
                        acc[ c ] = 0;
                    }
                }
                r.off.push_back( SI( r.vals.size() ) );
            }
        return r;
    }

    const Dist &at( double s ) {
        if ( s <= 0 ) return dist;
        // the coarse grid: one knot in `f`, `f` such that its step is about `s / 2`
        std::vector<double> kc[ D ];
        SI m[ D ], dims[ D ];
        for ( int a = 0; a < D; ++a ) {
            const double h = step( a );
            const SI f = std::max<SI>( 1, std::min<SI>( n[ a ], SI( s / ( 2 * h ) ) ) );
            for ( SI k = 0; k < n[ a ]; k += f )
                kc[ a ].push_back( knots[ a ][ k ] );
            kc[ a ].push_back( knots[ a ][ n[ a ] ] );
            m[ a ] = SI( kc[ a ].size() ) - 1;
            dims[ a ] = n[ a ] * Q;
        }

        // the blur at the Greville points, axis by axis: `[ ..., n_a Q, ... ]` -> `[ ..., m_a Q, ... ]`
        buf = src;
        for ( int a = 0; a < D; ++a ) {
            const Rows rows = axis_rows( a, s / unit( a ), kc[ a ] );
            SI pre = 1, post = 1;
            for ( int b = 0; b < a; ++b ) pre *= dims[ b ];
            for ( int b = a + 1; b < D; ++b ) post *= dims[ b ];
            const SI nin = dims[ a ], nout = m[ a ] * Q;
            tmp.assign( PI( pre * nout * post ), 0.0 );
            for ( SI r = 0; r < nout; ++r ) {
                for ( SI v = rows.off[ r ]; v < rows.off[ r + 1 ]; ++v ) {
                    const double wv = rows.vals[ PI( v ) ];
                    const SI col = rows.cols[ PI( v ) ];
                    for ( SI i = 0; i < pre; ++i ) {
                        const double *in = &buf[ PI( ( i * nin + col ) * post ) ];
                        double *o = &tmp[ PI( ( i * nout + r ) * post ) ];
                        for ( SI j = 0; j < post; ++j )
                            o[ j ] += wv * in[ j ];
                    }
                }
            }
            buf.swap( tmp );
            dims[ a ] = nout;
        }

        // back to `[ pixels..., Q^D ]`, and the mass of the image: `sum_pixels volume mean( coeffs )` ( the frame cancels out )
        SI total = 1;
        for ( int a = 0; a < D; ++a ) total *= m[ a ] * Q;
        out.assign( PI( total ), TF( 0 ) );
        double mass_c = 0;
        for ( SI pos = 0; pos < total; ++pos ) {
            SI rem = pos, k[ D ], al[ D ];
            for ( int a = D - 1; a >= 0; --a ) { const SI ia = rem % ( m[ a ] * Q ); rem /= m[ a ] * Q; k[ a ] = ia / Q; al[ a ] = ia % Q; }
            SI pix = 0, alf = 0;
            double vol = 1;
            for ( int a = 0; a < D; ++a ) { pix = pix * m[ a ] + k[ a ]; alf = alf * Q + al[ a ]; vol *= kc[ a ][ k[ a ] + 1 ] - kc[ a ][ k[ a ] ]; }
            mass_c += vol * buf[ PI( pos ) ];
            out[ PI( pix * dims_q() + alf ) ] = TF( buf[ PI( pos ) ] );
        }
        double mass_f = 0;
        for ( SI pos = 0; pos < SI( src.size() ); ++pos ) {
            SI rem = pos;
            double vol = 1;
            for ( int a = D - 1; a >= 0; --a ) { const SI ia = rem % ( n[ a ] * Q ); rem /= n[ a ] * Q; vol *= knots[ a ][ ia / Q + 1 ] - knots[ a ][ ia / Q ]; }
            mass_f += vol * src[ PI( pos ) ];
        }
        if ( mass_c > 0 )
            for ( auto &o : out )
                o = TF( double( o ) * mass_f / mass_c );

        // the views: the coefficients `[ m..., Q^D ]`, the knots `[ D, max( m ) + 1 ]` ( padded with the last one )
        SI width = 0;
        for ( int a = 0; a < D; ++a ) width = std::max( width, m[ a ] + 1 );
        knots_out.assign( PI( D * width ), KF( 0 ) );
        for ( int a = 0; a < D; ++a )
            for ( SI k = 0; k < width; ++k )
                knots_out[ PI( a * width + k ) ] = KF( kc[ a ][ std::min( k, m[ a ] ) ] );
        auto cshape = dist.coeffs.shape();
        for ( int a = 0; a < D; ++a )
            cshape.set( a, m[ a ] );
        auto kshape = dist.knots.shape();
        kshape.set( 1, width );
        using C = DECAYED_TYPE_OF( dist.coeffs );
        using K = DECAYED_TYPE_OF( dist.knots );
        // ( the strides in the type of the image's own: a framework that knows the width of the last axis at compile time gives its
        // other strides a different type than the contiguous ones of a new shape )
        auto cview = tensor_view<typename C::MemorySpace>( out.data(), cshape, typename C::AxisNames{},
                                                           typename C::Strides( contiguous_strides<typename C::TF>( cshape ) ) );
        auto kview = tensor_view<typename K::MemorySpace>( knots_out.data(), kshape, typename K::AxisNames{} );
        current.emplace( Dist{ dist.target_mass, dist.nb_dims, dist.shape, dist.values, dist.origin, dist.frame, kview,
                               dist.current_mass, dist.nb_cells_cum, dist.cell_cum_mass, dist.nb_coeffs, cview } );
        return *current;
    }

    static constexpr SI dims_q() { SI r = 1; for ( int a = 0; a < D; ++a ) r *= Q; return r; }
};


} // namespace sdotplan
} // namespace sdot
