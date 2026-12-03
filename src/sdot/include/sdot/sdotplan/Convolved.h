#pragma once

// THE CONVOLVED DENSITY, the primary template: `Convolved<Dist>` cannot convolve anything. A distribution
// that knows how to convolve itself specializes this template IN ITS OWN HEADER ( `sdotplan/convolved/<Dist>.h`,
// included at the end of `<Dist>.h` ): the solver thus includes no distribution -- that would require
// the generated header of each one, which only exists if a call has handled one.
//
// `at( s )` is the density at the width `s` of the continuation: `s = 0` the density itself, and as `s` grows a density positive
// on a CONVEX zone ( its envelope ), where every cell of a seed has mass. One notion per density, which every solver takes as it is:
//
// | density               | convex envelope                       | blur family ( `at( s )` )                                  | limit as s -> inf                 | CPU generic ( `Solve.h` ) | card ( `gpu/Newton2D.cuh` )      | grid 2D ( `grid/`, `gpu/GridNewton2D.cuh` ) | grid 3D ( `grid/GridNewton3D.h` ) |
// |-----------------------|---------------------------------------|------------------------------------------------------------|-----------------------------------|---------------------------|----------------------------------|---------------------------------------------|-----------------------------------|
// | constant, box         | the box                               | none needed                                                | itself                            | nothing to do             | nothing to do                    | "unit": nothing to do                       | nothing to do                     |
// | Polytope              | itself ( convex )                     | none needed ( start: its largest cube )                    | itself                            | nothing to do             | as a constant                    | n/a ( support is not the grid box )         | n/a                               |
// | Image, degree 0       | the image box ( the torus, periodic ) | separable gaussian, renormalized at the border, WRAPPED    | the constant of the box / torus   | yes, + the surprise ramps | yes, the same filter ( not       | CPU: its own `blur_values` ( box filters ); | none                              |
// |                       |                                       | along the periodic axes ( `convolved/Image.h` )            |                                   |                           | periodic: refused )              | card: none                                  |                                   |
// | Image, degree >= 1    | the image box ( the torus, periodic ) | Bernstein-Schoenberg of the gaussian blur on a coarser     | about the constant of the box /   | yes                       | none ( image1 )                  | "cells": none                               | none                              |
// |                       |                                       | grid, renormalized at the border, WRAPPED along the        | torus                             |                           |                                  |                                             |                                   |
// |                       |                                       | periodic axes ( `convolved/Image.h` )                      |                                   |                           |                                  |                                             |                                   |
// | periodic image,       | the period cell                       | the inner blur, repeated again ( `convolved/Periodic.h` )  | the constant of the torus         | yes                       | refused                          | n/a                                         | n/a                               |
// | polytope              |                                       |                                                            |                                   |                           |                                  |                                             |                                   |
// | SumOfGaussians        | the box of the 6 sigma boxes, or      | widths `sqrt( sigma^2 + s^2 )` ( `convolved/SumOfGaussians.h` ) | a flat gaussian: positive    | yes                       | yes                              | <= 8: coarse ladder ( `with_convolution` ); | yes ( `with_convolution` )        |
// |                       | `support_box`                         |                                                            | on the box                        |                           |                                  | more ( "cells" ): none                      |                                   |
// | CodimMesh             | its envelope box `[ lo, hi ]`         | `rho exp( -d^2 / s^2 )` ( `convolved/CodimMesh.h` )        | positive on the envelope box      | yes                       | refused                          | "cells": none                               | none                              |
// | Mesh ( 2D, 3D )       | the convex hull of its support ( the  | `( 1 - t ) A_k rho + t c 1_H`: the corner averages and the | `c 1_H`, uniform on the envelope  | yes                       | yes, the same path               | "cells": none ( can take `at( s )` )        | none ( can take `at( s )` )       |
// |                       | box under a periodicity ), stored by  | mixture with the envelope, one width drives both           |                                   |                           | ( `MeshPath` on host copies )    |                                             |                                   |
// |                       | Python ( `envelope_data` )            | ( `convolved/MeshPath.h`, `convolved/Mesh.h` )             |                                   |                           |                                  |                                             |                                   |
// | radial integrand,     | none, by design ( the ground )        | -                                                          | -                                 | no continuation           | sink: no continuation            | refused                                     | -                                 |
// | sink                  |                                       |                                                            |                                   |                           |                                  |                                             |                                   |
// | 1D ( SdotPlan1d )     | not applicable: exact solve           | -                                                          | -                                 | -                         | -                                | -                                           | -                                 |
//
// The start toward the envelope, when seeds lie outside it: Voronoi, the warm repair, then the similarity into the target's
// `inscribed_box` ( `Solve.h` ): the largest positive pixel cube of an image, the largest cube of a polytope or of a mesh's convex
// envelope ( a cube in one simplex when its support is convex ), CodimMesh's box widened, the domain box otherwise.
#include <optional>
#include <vector>
#include <cmath>

namespace sdot {
namespace sdotplan {

/// the distribution `dist` at width `s`: `at( s )` returns a reference valid until the next `at`
template<class Dist>
struct Convolved {
    const Dist &dist;
    Convolved( const Dist &dist ) : dist( dist ) {}
    static constexpr bool possible = false;              ///< nothing to convolve
    const Dist &at( double ) { return dist; }
    double min_scale( double ) const { return 0; }     ///< below which the convolution no longer changes anything
};

} // namespace sdotplan
} // namespace sdot
