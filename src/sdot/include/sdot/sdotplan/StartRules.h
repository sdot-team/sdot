#pragma once

// THE RULES OF THE START that every solver shares ( `Solve.h` on the CPU, `gpu/Newton2D.cuh` on the card ): when a start is
// replaced by another. Decisions only, on numbers the solver has already reduced ( the smallest mass, the cells under a threshold ):
// the starts themselves ( the similarity's weights, the diagrams ) stay the solvers'.

namespace sdot {
namespace sdotplan {

/// THE SIMILARITY START ( `Solve.h::similarity` ): the cloud contracted and translated into a box inside the support ( the target's
/// inscribed box, else the box of the domain ), where every cell holds a neighbourhood of its seed, hence mass.
///   - TRIED on an EMPTY cell, and on a cell under `small` ( the threshold of AUTO, `continuation_threshold * nu_min` ) when no blur
///     can bring it mass ( `blur_helps`: a density with a continuation, AUTO on, no sink nor radial integrand );
///   - KEPT when it does better: a larger smallest mass, or as large with fewer cells under `small` ( seeds outside an image's box:
///     both starts have a smallest mass of 0, the count tells them apart );
///   - a TIE with a blur ( `wide_tie` ): the two smallest masses are those of the WIDEST stage, where the continuation would start,
///     before the count ( seeds outside the convex envelope of a mesh have no mass at any width from the Voronoi, and some from the
///     similarity in it ).
struct SimilarityRule {
    double small      = 0;
    bool   blur_helps = false;

    bool        tried( double min_mass ) const { return min_mass <= 0 || ( ! blur_helps && min_mass < small ); }
    bool        wide_tie( double m1, double m0 ) const { return m1 == m0 && blur_helps; }
    static bool kept( double m1, double m0, long long nb_small1, long long nb_small0 ) { return m1 > m0 || ( m1 == m0 && nb_small1 < nb_small0 ); }
};

} // namespace sdotplan
} // namespace sdot
