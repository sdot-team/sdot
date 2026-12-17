"""Quantization of the uniform density on a torus: energy with its exact Hessian, descents, and the defects of a state.

    energy      what is minimized: equal masses ( W2^2 ) or free masses ( Voronoi )
    descents    Lloyd, Nesterov, L-BFGS, and the Newton finish that certifies a local minimum
    starts      random, perfect crystal, a rotated grain in a crystal
    defects     coordination, orientation, grains
    diagram     the periodic power diagram ( the low level )

The area of a cell is 1: energies, moves and eigenvalues do not depend on `n`."""
