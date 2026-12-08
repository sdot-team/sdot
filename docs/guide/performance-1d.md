# Performance: 1D Transport

The 1D plans of [1D Transport](./one-d), on batches of 256 independent problems: the threads of the host, or the card,
share them. Two kinds of measures only: diracs, and images of affine pixels ( `Image( degree = 1 )`, a piecewise linear
density ). Three cases:

1. [semi-discrete transports](#semi-discrete-transports): diracs against an image;
2. [transports between two images](#between-two-images), two continuous densities;
3. [against POT](#against-pot), on the transport between two images, discretized for POT.

The images sample sums of two thin gaussians ( standard deviation 0.05 ), shifted from one problem to the next. The diracs
are drawn uniformly. Everything is in double; the inputs are already where the computation runs, and the time stops when
the costs are on the host.

## Semi-discrete transports

`SdotPlan1d` on a batch: each problem's diracs sorted, then one sweep along its target, an image of 1e4 pixels. The costs
are exact.

<BenchChart chart="one_d" />

256 transports of 1e6 diracs take 0.60 s on 128 cores, 0.09 s on an H100.

## Between two images

`ContinuousOtPlan1d` between two images: no sort, the merge of the pixels of both, O( pixels ).

<BenchChart chart="one_d_images" />

256 pairs of images of 1e6 pixels take 0.33 s on 128 cores, 75 ms on an H100 and 1.6 s on a 2080 Ti, whose double runs at
1/32 of its float rate.

The cost is exact up to the quadrature of each merged piece: against an affine target, the transport map involves a
square root, and so does its integral ( a closed form with an arcsinh, unstable when a slope vanishes ). Seven
Gauss-Legendre points per piece agree with a 64-point reference to 7e-15 on images of 1024 pixels.

The column `error` of the tables compares each $W_2$ with a reference computed apart, in numpy, by a code that shares
nothing with sdot's: both quantile functions, on the merge of their breakpoints in mass, 8 Gauss-Legendre points per merged
piece. sdot agrees with it to 1e-15 at 1e3 pixels and to 2e-13 at 1e6, on the CPU and on the cards.

## Over the threads

The problems are independent: the threads share them.

<BenchChart chart="one_d_threads" />

The images gain 74 times on 128 cores ( 3.0 s on one thread, 40 ms ), the diracs 15 times; the diracs gain little past
32 threads, bound by the memory.

## Against POT

POT has no continuous transport. The fair comparison is therefore on two continuous densities, both discretized alike
for POT: each image becomes `m` diracs, the centres of a regular grid of its support weighted by the masses of their
cells, the same number on both sides, then `ot.wasserstein_1d( p = 2 )`, one column per pair. The more diracs, the closer
POT gets to the continuous $W_2$, which sdot computes exactly: the chart puts the time of each method against the error
on $W_2$. The two do not solve the same problem; the chart gives the time POT needs for a given accuracy, at
as many threads: sdot on one thread against POT on numpy, on all the cores against POT on torch, and on the card against
POT on its jax backend.

<BenchChart chart="one_d_pot" />

POT's error on $W_2$ decreases as 1 / m² ( two digits per decade of diracs ). sdot, exact, takes 14 ms on 128 cores:
POT on torch, on the same cores, takes 56 ms for an error of 2.4e-6, 0.32 s for 2.4e-8 and 25 s for 2.7e-12. On one
thread, 0.30 s for sdot against 0.61 s for POT on numpy at 2.4e-8. On the H100, POT is faster down to about 1e-8 ( 3.5 ms
for 2.4e-6, 7.6 ms for 2.4e-8, against 8.7 ms for sdot, of which 0.75 ms of kernels: the rest is the cost of the calls ),
and slower beyond ( 34 ms for 2.6e-9, 1.6 s for 2.6e-11, 6.4 s for 2.4e-12 with 1e6 diracs per image ).

## The tables

::: details Semi-discrete transports
<BenchTable table="one_d" />
:::

::: details Between two images
<BenchTable table="one_d_images" />
:::

::: details Over the threads
<BenchTable table="one_d_threads" />
:::

::: details Against POT
<BenchTable table="one_d_pot" />

<BenchTable table="one_d_pot_sdot" />
:::

The numbers come from [`bench/bench_1d.py`](https://github.com/sdot-team/sdot/tree/main/bench/bench_1d.py), jobs
`one_d*` of [`bench/page.py`](https://github.com/sdot-team/sdot/tree/main/bench/page.py). The machines and the protocol
are on the [appendix](./performance-setup#setup-and-protocol).
