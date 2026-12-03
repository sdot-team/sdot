---
title: Image Correlation
description: Find the displacement of an object between two images by moving the nodes of a mesh that carries diracs, so as to minimize W2. Rigid motion, noise, and diracs from an optimal quantization.
tags: [image, gradient, torch, jax, quantization, 2d, wasserstein]
image: /examples/img/image-correlation.png
order: 4
---

<script setup>
import { withBase } from 'vitepress'
</script>

# Image Correlation

Two images show the same object, before and after it moved. Image correlation looks for the **displacement field** $u$ that sends
the first one onto the second. In mechanics, $u$ is expected to be continuous: the material neither tears nor overlaps.

Here, the whole mass of the object is seen in both images ( a fluorescence, an X-ray projection... ): the second image is the
first one transported by the motion. A transport plan between them is not the answer though: the optimal map is the gradient of a
convex function, which a rotation is not, and nothing makes it continuous where the images are noisy.

The displacement is therefore looked for in a finite element space. The first image is a sum of diracs $\sum_i m_i \delta_{X_i}$,
and the diracs follow a mesh, whose nodes move by $U_a$:

$$
x_i( U ) = X_i + \sum_a N_a( X_i ) \, U_a, \qquad \min_U \; W_2^2\Big( \sum_i m_i \, \delta_{x_i( U )}, \; g \Big),
$$

where $N_a$ are the shape functions of the mesh and $g$ the second image. W2 compares the whole images at once: there is no
window, and no need to start near the solution.

## The mesh

Bilinear elements on a grid: the displacement of a point is the bilinear interpolation of those of the 4 nodes of its element.
`matrix( X )` is the same as a matrix $N$, so that the displacements of the diracs are $N U$.

<<< @/examples/image_correlation.py#mesh{python}

## The diracs

The simplest: one dirac per pixel of the first image that holds mass, at its center, of mass its value.

<<< @/examples/image_correlation.py#pixels{python}

## Four ways to find the displacement

The iterative solvers below solve one transport per step, each time from the solution of the previous one ( `OtProblem` keeps it ).
On noisy images, the masses of the diracs are very uneven, and a transport may stagnate just above its tolerance:

<<< @/examples/image_correlation.py#solve{python}

### L-BFGS on W2

The loss is a plain function of the nodal displacements, and its gradient comes from the autodiff of the framework. With
PyTorch, `OtProblem` starts each transport from the previous one: a few Newton steps per evaluation. The JAX version calls
`sdot.w2` under `jit`, from scratch each time, and is several times slower here.

::: code-group

<<< @/examples/image_correlation.py#lbfgs{python} [PyTorch]

<<< @/examples/image_correlation.py#lbfgs_jax{python} [JAX]

:::

### The transport alone

Each dirac goes to the barycenter $b_i$ of its cell, and the mesh follows these displacements as well as it can ( least squares
weighted by the masses ). This is what a transport map gives without the mesh in the loss.

<<< @/examples/image_correlation.py#direct{python}

### The Lloyd step, projected on the mesh

The gradient of $W_2^2$ with respect to the position of a dirac is $2 m_i ( x_i - b_i )$, so with respect to the nodes it is
$2 N^T M ( x - b )$, with $M$ the diagonal of the masses. Taking $2 N^T M N$ as the Hessian gives a step that moves the mesh
towards the barycenters as well as it can, and starting again from there gives the [Lloyd](./lloyd-quantization) iterations
on the mesh. The transport alone is the first of these steps.

<<< @/examples/image_correlation.py#lloyd{python}

### Newton, with the exact Hessian

The Lloyd step takes $2 N^T M N$ for the Hessian. It is an upper bound: $W_2^2$ is the quadratic $\sum_i m_i |x_i|^2$ minus a convex
function of the positions, so the Lloyd step always descends, but slowly ( it is a majorization-minimization ). The exact Hessian
subtracts the convex part:

$$
\nabla^2_U W_2^2 = 2 N^T M N - 2 N^T M \frac{\partial b}{\partial U},
$$

where $\partial b / \partial U$ holds the motion of the barycenters with the diracs, the implicit derivative of the weights of the
transport included. sdot differentiates the barycenters of a plan: the matrix $N^T M \, \partial b / \partial U$ is made of one
vector-Jacobian product per nodal unknown. Newton then converges in a few iterations, quadratically. Far from the solution, where
the Hessian may not be positive, the Lloyd step takes over.

<<< @/examples/image_correlation.py#newton{python}

### Coarse to fine

Each solver runs first on a mesh of 2 elements over the region of interest, then on meshes twice finer, each one starting from the
displacement found on the previous one. The coarse meshes see the large motion; the fine ones the details.

<<< @/examples/image_correlation.py#coarse_to_fine{python}

## A rigid motion, and noise

The object is a speckled plate pierced by three holes. It turns by 6° and moves by ( 5, -3 ) pixels, in images of 128 × 128
pixels. A rigid motion is in the space of the mesh: without noise, the exact nodal displacements are a minimizer, and the error
measures the solvers.

The noise is that of a photon count: Poisson, with a given number of photons at the brightest pixel. The black stays black. Both
images are noisy, independently, and each level is drawn 8 times. The error is the root mean square, over the nodes and the
draws, of the error on the nodal displacements, in pixels, on the three meshes of the coarse to fine sequence: 2 × 1, 4 × 2 and
8 × 4 elements.

As a reference, the last column is [pyxel](https://github.com/jcpassieux/pyxel), a finite element DIC library, on the same images,
the same draws and the same meshes: gray level conservation, a modified Gauss-Newton started by its multiscale initialization,
no regularization ( [`image_correlation_pyxel.py`](https://github.com/sdot-team/sdot/blob/main/docs/examples/image_correlation_pyxel.py) ).

| photons | transport alone | Lloyd | L-BFGS | Newton | pyxel |
|---|---|---|---|---|---|
| ∞ | 3.03 / 3.33 / 3.28 | 0.007 / 0.010 / 0.037 | 0.006 / 0.011 / 0.041 | 0.006 / 0.011 / 0.042 | 0.004 / 0.005 / 0.010 |
| 1000 | 3.04 / 3.33 / 3.28 | 0.118 / 0.156 / 0.219 | 0.118 / 0.157 / 0.221 | 0.118 / 0.157 / 0.221 | 0.046 / 0.073 / 0.190 |
| 100 | 3.05 / 3.35 / 3.29 | 0.300 / 0.401 / 0.616 | 0.300 / 0.402 / 0.619 | 0.300 / 0.402 / 0.619 | 0.240 / 0.345 / 0.942 |
| 30 | 3.08 / 3.39 / 3.34 | 0.546 / 0.839 / 1.352 | 0.546 / 0.840 / 1.355 | 0.546 / 0.840 / 1.350 | 0.844 / 1.251 / 2.552 |

<iframe
  :src="withBase('/examples/image-correlation-pixels.html') + '?wheel=0&touch=0'"
  title="Image correlation with one dirac per pixel"
  loading="lazy"
  allowfullscreen
  style="width: 100%; height: 60vh; min-height: 380px; border: 0; display: block; margin: 1.5rem 0 0.5rem;"
></iframe>
<p style="text-align: right; margin: 0"><a :href="withBase('/examples/image-correlation-pixels.html')" target="_blank">Open in a separate page ↗</a></p>

The second image, with 100 photons at the brightest pixel, the mesh and its diracs at each iteration of Newton, coarse to fine.
The menu shows the first image and the true position of the mesh ( green ).

- **The transport alone** misses the motion by 3 pixels whatever the noise: the optimal map does not rotate.
- **Lloyd, L-BFGS and Newton** find the same displacement: they minimize the same function. They differ by their cost:
  Newton converges in about ten iterations in all, Lloyd and L-BFGS in some hundred. A Newton iteration costs more, though: one
  vector-Jacobian product per nodal unknown for the Hessian.
- **The error grows with the mesh**: the rigid motion is exact on the 2 × 1 mesh already, and the extra nodes only fit the noise.
- **Against pyxel**: without noise and with little of it, the gray level conservation is more accurate, up to 2.5 times on the
  coarse mesh. As the noise grows, W2 holds better: at 100 photons it is ahead on the fine mesh, at 30 photons on all of them. A
  likely reason: W2 needs no gradient of the image, where the noise weighs most.

## Diracs from an optimal quantization

One dirac per pixel puts diracs wherever the image is not black, with masses that carry the noise of each pixel. An
[optimal quantization](./lloyd-quantization) of the first image places instead $n$ diracs of equal masses where the mass is:
none in the holes nor around the plate, more in the bright spots of the speckle.

<<< @/examples/image_correlation.py#quantized{python}

With 2000 diracs ( the plate covers about 3700 pixels ), the same solvers and the same draws:

| photons | transport alone | Lloyd | L-BFGS | Newton | pyxel |
|---|---|---|---|---|---|
| ∞ | 3.04 / 3.33 / 3.29 | 0.006 / 0.006 / 0.035 | 0.004 / 0.009 / 0.039 | 0.004 / 0.009 / 0.039 | 0.004 / 0.005 / 0.010 |
| 1000 | 3.04 / 3.34 / 3.29 | 0.118 / 0.155 / 0.212 | 0.118 / 0.156 / 0.214 | 0.118 / 0.156 / 0.214 | 0.046 / 0.073 / 0.190 |
| 100 | 3.05 / 3.35 / 3.30 | 0.301 / 0.405 / 0.593 | 0.301 / 0.405 / 0.595 | 0.301 / 0.405 / 0.595 | 0.240 / 0.345 / 0.942 |
| 30 | 3.08 / 3.39 / 3.35 | 0.548 / 0.839 / 1.279 | 0.547 / 0.840 / 1.281 | 0.527 / 0.799 / 1.191 ( 7 draws of 8 ) | 0.844 / 1.251 / 2.552 |

<iframe
  :src="withBase('/examples/image-correlation-quantized.html') + '?wheel=0&touch=0'"
  title="Image correlation with diracs from an optimal quantization"
  loading="lazy"
  allowfullscreen
  style="width: 100%; height: 60vh; min-height: 380px; border: 0; display: block; margin: 1.5rem 0 0.5rem;"
></iframe>
<p style="text-align: right; margin: 0"><a :href="withBase('/examples/image-correlation-quantized.html')" target="_blank">Open in a separate page ↗</a></p>

With about half as many diracs, the errors are those of one dirac per pixel on the coarse meshes, and a little lower on the fine
one, where each node sees fewer pixels. At 30 photons, one draw out of 8 stops Newton: one of its transports does not converge.

## A speckle seen through a window

In practice, the camera sees only part of the object: the mass that leaves the window between the two images is replaced by mass
that comes in. Here the object is the photo of a speckle, the usual pattern of DIC, its gray level the mass, and the window is the
whole image ( 240 × 240 pixels ). The diracs come from a **region of interest** inside the first image, 36 pixels from its edges,
and weigh what they hold: less than the second image. The transport is then [partial](/guide/ground-metrics/partial): the diracs
take the part of the second image that is closest to them, which is the region moved if the motion is small ( here a rotation of
1° and a translation of ( 2.5, -1.5 ) pixels, 4.6 pixels at most in the window ).

```python
lloyd( X, masses, g, mesh, U, partial = True )     # SumOfDiracs( x, masses, target_mass = None ), Image( g, target_mass = None )
```

**The edges are biased.** The diracs at the edge of the region find, just outside it, mass that no other dirac wants: they take
some of it, and the region swells. Without noise, the inner nodes are within 0.002 pixel of the truth on the coarse mesh, the edge
nodes 0.045 pixel off, up to 0.2 pixel on the fine one. A **guard band** of 16 pixels around the region moves the bias away from
it: the diracs and the mesh cover the region grown by the band, and the error is read inside, at the nodes of the meshes over the
region alone. ( Letting the diracs of the band ride with a mesh over the region, without moving it, takes the bias away too, but
Lloyd then no longer lowers one fixed quantity: on the 8 × 8 mesh it went away from the solution for some draws. )

<<< @/examples/image_correlation.py#window{python}

<<< @/examples/image_correlation.py#speckle_solve{python}

The same noise levels and draws as above, the error on the nodes of the meshes of 2 × 2, 4 × 4 and 8 × 8 elements, and pyxel on
the same meshes:

TABLE_SPECKLE

<iframe
  :src="withBase('/examples/image-correlation-speckle.html') + '?wheel=0&touch=0'"
  title="Image correlation of a speckle seen through a window"
  loading="lazy"
  allowfullscreen
  style="width: 100%; height: 60vh; min-height: 380px; border: 0; display: block; margin: 1.5rem 0 0.5rem;"
></iframe>
<p style="text-align: right; margin: 0"><a :href="withBase('/examples/image-correlation-speckle.html')" target="_blank">Open in a separate page ↗</a></p>

The second image with 1000 photons at the brightest pixel, the region of interest ( red ), the mesh and one dirac in 4 ( those of
the guard band in purple ), at the iterations of Lloyd, coarse to fine.

COMMENT_SPECKLE

## Reproducing the pages

The viewers, the table and the picture of the gallery are written by
[`docs/examples/image_correlation.py`](https://github.com/sdot-team/sdot/blob/main/docs/examples/image_correlation.py):

```bash
python docs/examples/image_correlation.py check              # one solve per method, without noise
python docs/examples/image_correlation.py study pixels       # the noise study, some 30 minutes each
python docs/examples/image_correlation.py study quantized
python docs/examples/image_correlation_pyxel.py              # pyxel, in an environment of its own ( pip install pyxel-dic )
python docs/examples/image_correlation.py table              # the tables
python docs/examples/image_correlation.py pages              # the viewers
python docs/examples/image_correlation.py speckle-study      # the speckle, some hours ( a few minutes a draw, 50 draws )
python docs/examples/image_correlation_pyxel.py speckle
python docs/examples/image_correlation.py speckle-table
python docs/examples/image_correlation.py speckle-page
```
