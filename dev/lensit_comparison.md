# Flat-sky solver against LensIt

`dev/compare_lensit.py` (usage in its docstring) runs both codes on the same masked simulations; LensIt at commit dfbb1bf,
with its Python 2 integer divisions patched in memory. It checks the lensing operator and its adjoint, the Wiener filter
at the true phi, the likelihood gradient, and the MAP without a mean field. Sharp masks, 4' beam, lmax 1500 (unlensed
2000), four cores of an otherwise idle machine. The qebias times are from before the compiled flat-sky kernels
(`iterative/_flat.c`), which make its masked filter 1.4 to 2.5 times faster. LensIt lenses on a grid of twice the resolution; qebias on the data grid by
default.

## Consistency

| | `T` disc, 3 muK' | `T` disc, 30 muK' | `EB` disc, 3 muK' | `TEB` disc with holes, 3 muK' |
|---|---|---|---|---|
| n, box | 256, 15 deg | 256, 15 deg | 256, 15 deg | 128, 7.5 deg |
| lensing, same grid: relative difference | 3e-11 | 3e-11 | 3e-11 | 3e-11 |
| its adjoint | 8e-11 | 8e-11 | 8e-11 | 9e-11 |
| residual of the qebias filter solution in LensIt's equation | 3e-10 | 2e-10 | 1e-9 | 3e-10 |
| likelihood gradient at the same solution | 1e-5 | 6e-8 | 3e-8 | 2e-6 |
| qebias default grid against the finer grid: filter solution | 2e-6 | 2e-6 | 2e-5 | 3e-6 |
| the same, likelihood gradient | 3e-4 | 3e-4 | 2e-4 | 2e-4 |

So the two codes solve the same equations. The gradient differences are due to the interpolation accuracy (1e-13 for a
common residual and grid at a tighter setting).

## Speed of the filter

Time to a given error of the solution, relative to a tight qebias solution, excluding set-up. LensIt was stopped at 25 s;
its best preconditioner is quoted, of multigrid (the default), multigrid with an exact inner product, multigrid with
lensed coarse levels, and diagonal.

| | qebias set-up | qebias | LensIt |
|---|---|---|---|
| `T`, 3 muK' | 2.2 s | 1e-4 in 3.7 s | error 0.3 at 25 s |
| `T`, 30 muK' | 2.0 s | 1e-4 in 2.4 s | 1e-1 in 7 s, 1e-3 in 21 s |
| `EB`, 3 muK' | 0.3 s | 1e-2 in 0.9 s, 1e-3 in 1.5 s | 1e-1 in 5 s, 1e-2 in 17 s |
| `TEB`, 3 muK' | 3.9 s | 6e-4 in 4.4 s | error 0.5 at 25 s |

The default multigrid of LensIt stops with a singular matrix for `T` at 30 muK'. For `T` at 3 muK' most of the LensIt
error is in the unobserved area: 0.08 in the observed pixels with the diagonal preconditioner, which matters less for
the gradient. One application of the lensed operator takes LensIt 50 to 100 ms at n = 256, on its four times larger grid;
lensing and its adjoint take qebias 6 to 11 ms.

### Without a mask, uniform noise

LensIt then has a second solver, conjugate gradients on the lensed data covariance `b D C D^T b + N` in harmonic space
(`ffs_lencov_alm`), much faster here than its masked filter. Time (iterations) to an error of about 1e-3, n = 256, 15 deg:

| | qebias | LensIt, uniform-noise solver | LensIt, masked filter (diagonal) |
|---|---|---|---|
| `T`, 3 muK' | 0.1 s (4) | 0.2 s (4) | error 0.1 at 20 s |
| `T`, 30 muK' | 0.1 s (4) | 0.2 s (4) | 1.1 s (18) |
| `EB`, 3 muK' | 0.3 to 0.4 s (15 to 21) | 1.8 s (18) | 2.8 s (24) |
| `TEB`, 3 muK' | 0.6 s (14) | 3.2 s (15) | not converged |

The iteration counts are the same; qebias is faster by the cost of an iteration (its grid has a quarter of the pixels). The
large differences above are therefore due to the mask, which rules this solver out.

## MAP without a mean field (n = 128, 7.5 deg)

| | qebias | LensIt | relative difference of phi | J(LensIt) - J(qebias) |
|---|---|---|---|---|
| `EB`, 3 muK' | converged, 16 evaluations, 4 s | 15 iterations, 31 s | 2e-3 to 4e-3 | -0.0004 |
| `T`, 15 muK' | converged, 5 evaluations, 1 s | 15 iterations, 20 s | 1e-2 to 3e-2 | 0.002 |

J is minus the log posterior in the units of qebias, evaluated by qebias for both. In `T` the LensIt iterations keep
fluctuating by 1 to 3%, with no change of the posterior that matters.
