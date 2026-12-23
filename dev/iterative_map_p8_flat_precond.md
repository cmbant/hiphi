# Plan: flat-sky masked Wiener filter (strip blocks), and schemes shared with the sphere

Status: stages 1, 2 and 4 implemented (`iterative/flatstrip.py`, the flat branches of
`WienerFilter._solve_pixel_dual`, `tests/test_iterative_flatstrip.py`); stages 0, 3 and 5 are not (0 and 3 by decision, see below). The plan below
is as first written, apart from this section. The prototypes are `dev/proto_flat_dense.py` (small dense boxes, no
package dependence) and `dev/proto_flat_congruence.py` (the package solvers with one preconditioner replaced).

## 0. Outcome, and what an independent review changed

Implemented:
- `_StripBlockPrecond`: one complex Hermitian block per l_y >= 0 over the l_x of the data band and over all active
  fields jointly (T, E, B: the TE correlation and the E-B coupling of the mask are exact, with no congruence),
  assembled from the circulant of the weight profile and stored as explicit inverses. Exact for a weight depending
  on one axis (2 iterations).
- `_StripSweepPrecond`: x, y, x sweep of the strips of the column-wise and row-wise *peak* weights. With references
  that dominate the weight each strip has spectrum in (0, 1] (up to 1.56 with the weak modes left out, below), so the sweep is SPD without damping (the plan's "mean
  over observed pixels" would have needed damping).
- Flat `"dual_fcg"`: harmonic PCG with these at `phi = 0`, and at a lensed `phi` the perturbation FGMRES of the
  sphere (with its polarization delensing correction), which needed only three flat-specific changes. Without a
  patch edge the reference is the isotropic preconditioner, bounded by 2(a).
- A footprint guard (`strip_footprint_ok`): patches that do not fill their bounding rectangle to 95% keep the
  earlier solver.

Measured (15 deg, n = 256, 4' beam, lmax 1500, tolerance 1e-6): sharp patch `T` 3 muK-arcmin 39 iterations at
`phi = 0` and 8 outer at a lensed `phi` (4 s); 1 muK-arcmin 89 and 8; `TEB` 39 and 15 (26 s); depth variation alone
16 and 8; holes alone 20 and 8; a 4-iteration masked MAP run without solver warnings for `T` and `TEB`.

Changes from the review:
- **Stage 0 is not implemented.** The congruence form is right for an unmasked box at high S/N but is worse than
  the present form on noise-dominated modes (there M A is about D^-2): apodized borders and shallow data, which are
  the default paths of `"data"` and `"delens"`, lose up to a factor 4 in iterations, and no fixed floor works at all
  depths. It would need an adaptive choice at set-up and a no-regression grid over depth and footprint. With the
  flat `"dual_fcg"` path above, high-S/N depth variation no longer goes through the static dual form, so the gain
  left is for curved `"data"` only.
- The dense prototype boxes are 316 modes (n = 32) and 796 (n = 48), 1 to 2 degrees wide. The reviewer's exact
  strip blocks at 10 degrees and lmax 3000 gave 13 iterations at 3 muK-arcmin (26 at 1), independent of box size.
- A joint E-B block costs 4 times the memory of an E block and TEB 9 times, not "twice".
- **Stage 3 (hole Woodbury) is not needed on the flat sky at these depths:** holes add a few iterations.

Added after the first implementation:
- batched `phi = 0` solves on the flat sky (`solve_zero_batch`, used by the mean-field and debiasing simulations):
  8 `TEB` solves in 16 s against 33 s, and the 4-iteration masked `TEB` MAP run in 105 s against 234 s;
- diagonal strip directions (profiles over (i + j) or (i - j) mod n, exact as the axis ones), and the choice of
  the axis pair or the diagonal pair by how tightly it bounds the footprint.

Tried and not adopted (15 deg, n = 256, lmax 1500, `T`):
- **Corner term at 1 muK-arcmin** (89 iterations at `phi = 0`, 3.7 s). The slowest mode of the swept operator lies
  entirely outside the patch, half of it within 16 pixels of the corners. A Galerkin term on the signals of the
  pixels around the corners (observed or not) reduces 89 to 52 (324 columns) or 40 (1156), but costs 11 s and 27 s:
  not worth it. Corner pixels inside the patch only, or all modes below l = 150 or 300, do not help (72 to 80).
- **Octagons and discs** with sweeps over all four directions: 150 to 300 iterations without convergence. Now
  explained, and solved with tiles: Secs. 0b and 0c.

Open: footprints that are not rectangles or diamonds (Sec. 0b); real cos/sin blocks, per-field caps and HODLR for boxes where
the dense complex blocks are too large; stage 5.

## 0b. Reassessment: any footprint (prototype; the package version is in Sec. 0c)

The prototype script has been replaced by `iterative/flatstrip.py`. `T`, `EB`, `TEB`, 4' beam, lmax 1500, tolerance 1e-6, box 15 deg at n = 256.

**Why the strips work, and why the octagon did not.** The strip sweep is overlapping Schwarz on the *masked* region:
each strip solves for part of it exactly, and the parts overlap at the corners. The octagon test failed because a
diagonal strip on the torus repeats every box/sqrt(2): with a patch 0.7 of the box wide, the diagonal profiles had no
empty part and never saw the cut corners. With a patch of half the box the same four-direction sweep takes 23
iterations. A disc still does not converge (2e-5 after 150): the slivers between it and the octagon are left out.

**Tiles.** With w_max the peak weight, A = A_full - U U^T with one column of U per pixel of missing weight
(w_max - w: mask, holes, apodization and depth alike), and A^-1 = F + F U K^-1 U^T F with F = A_full^-1 diagonal in l
and K = 1 - U^T F U a table look-up. K^-1 is replaced by the sum of its inverses on overlapping tiles (16 pixels plus
8 on each side). An application costs two FFT pairs and small dense products; fully masked tiles share one inverse.
Tiles alone slow down as the box grows (116 iterations at n = 128, 229 at n = 256): a global part is needed. The best
found is the present strip sweep of the bounding rectangle, applied before and after the tiles:

| `phi = 0` iterations, n = 256, `T` | tiles | tiles + modes l < 300 | tiles + strips |
|---|---|---|---|
| disc, 3 muK-arcmin | 229 | 113 | **56** |
| disc, 1 muK-arcmin | - | > 250 | **127** |
| irregular outline, island, 30 holes, depth varying by 2.3 | > 250 | 106 | **100** |
| disc apodized to zero | 197 | 100 | **62** |
| sharp rectangle (strips alone: 39) | - | 117 | **19** |
| disc, `TEB`, n = 128 | 115 | 87 | **42** |
| disc, `EB`, n = 128 | 54 | **23** | 27 |

The isotropic preconditioner is at 1e-3 after 3000 iterations on the disc (n = 128). With tiles + strips in the
existing lensed solver, unchanged:

| case | `phi = 0` | lensed `phi`, outer iterations |
|---|---|---|
| disc `T`, n = 256 | 56, 10 s | 8, 27 s |
| irregular `T`, n = 256 | 100, 30 s | 8, 59 s |
| disc `TEB`, n = 128 | 42, 14 s | 13, 32 s |
| disc `EB`, n = 128 | 27, 14 s | 14, 27 s |

Times include the set-up (2 to 13 s each for `phi = 0` and lensed; 41 to 127 MB) and are for unoptimized Python.
The lensed count is as for rectangles, so the time is all in the inner solves.

**Rejected: hierarchical low-rank (HODLR) inverse of the pixel covariance** (n = 128 and 256, `T`). Compressed to the
noise level it is accurate (3 iterations) but the rank is about the number of modes in half the patch (2700; set-up
over 200 s), also when the band limit is moved out to where S/N < 1. Compressing the scaled off-diagonal blocks
instead gives small ranks (about 100) but the smallest eigenvalue of the preconditioned matrix is about 1e-5: the
halves nearly cancel at high S/N, so each would be needed to a relative accuracy of about N/S.

## 0c. Implemented

`_TileSchwarz` and `_StripSweepPrecond(tiles=...)` in `iterative/flatstrip.py`, for every footprint the strips alone do
not describe; the footprint guard and the fallback to the pixel-dual solver are gone (except `prec="iso"`). An independent
review of the plan (agy) contributed most of the differences from the prototype:

| change from the prototype | effect |
|---|---|
| sweep x, y, tiles, y, x instead of (x, y, x), tiles, (x, y, x) | a third fewer strip applications, same iterations; SPD for any tile term |
| tile sum divided by the number of tiles over a pixel | 61 to 51 iterations (disc), 101 to 87 (irregular), 46 to 35 (`TEB` disc) |
| only pixels below 0.3 of the peak weight enter tiles | tiles grow with the edges, not the area; condition number at most 1 / 0.3 worse |
| tile inverses truncated at 0.3, from a randomized subspace | same iterations, 2 to 4 times faster set-up |
| exact 2 x 2 missing weight and largest eigenvalue for Q, U | condition number 15 times smaller for unequal Q and U noise (also a fault of the strips alone) |
| fully masked tiles applied together, precomputed indices | 3 to 5 times faster iterations |
| tile size from pi / l_eff and from the width of the gap left by the strips | fixed pixel sizes failed for oversampled maps and at n = 512 |

Dense check (n = 24, unpreconditioned condition number 3e4 to 5e4): 1.5 to 2.8 with strips and tiles. Timings are in
the README. Also changed: a field without any data no longer fails in the strip set-up; the quadratic-estimator and MAP
filters share their factorization and, on the flat sky too, the `phi = 0` solution of the data.

A second pair of reviews, of the code, found: NaN, and a zero solution reported as converged, for unequal Q and U weights
(the peak weight times dx^2 / dx^2 can be a rounding error below the weight); preconditioners pickled with the noise model
and freed late; one pixel 2000 times deeper than the rest switching the tiles off (the reference weight now ignores the
deepest 1%; such a disc needs 184 iterations, 44 without the pixel). **The coverage of the tiles must be constant:** cells
that do not divide n covered some pixels 1 or 3 times per axis. Evenly spaced tiles of a fixed width, as the review
suggested, made this worse (a hole of radius 10 pixels at n = 64: 20 to over 250 iterations depending on its position,
against 20 to 24). A tile is now two consecutive cells of an even grid, so that every pixel is in exactly four: 20 to 22 at
any position. Set-up also skips the 2 x 2 algebra without a QU weight and sizes the random subspace by the modes above
the truncation (`TEB` disc, n = 128: 9.6 to 5.2 s).

Suggested by the reviews and not adopted: tiles for a deep disc inside a survey 500 times shallower (it converges, in 99
iterations against 25); rescaling before the float32 products (the whitened residual is dimensionless and of order 1);
locks and nested pools (one solver per thread pool); one factorization for the unlensed and lensed covariances through a per-mode
congruence (saves a few seconds once per run, slower for deep B); averaged strips in one sweep (23% faster at n = 512
only); a low-l Galerkin solve for a central hole (2.2 to 1.8 s).

**`"whitened"` at a lensed phi** now continues the inverse noise to lmax_unl (`_get_M_iso_len`). At tolerance 1e-5, flat `EB`
(lmax 1500, lmax_unl 2000) takes 33 iterations instead of 189, flat `TEB` 125 instead of over 300 (error 2e-2), full-sky
`EB` (500, 800) 66 instead of over 300. The extended preconditioner hides the error of a warm start on modes that lensing
leaves uncoupled, so these solves also stop on |r| / |u|. Close to phi = 0 a warm start is slower than before (`TEB`:
84 iterations against 15 for a deflection 0.05 of the true one).

**Memory of the strip blocks.** Modes with S/N < 0.1 in power (per field, at the peak weight) are left out. The left-out part of
the operator has norm e <= 0.2 (both T and E of a mode, fully correlated; close to 0.1 for CMB spectra). With the rest solved
exactly, the product with the reference operator has eigenvalues at most 1 + e/2 + (e + e^2/4)^1/2 = 1.56, below the
limit of 2 of the sweep. Blocks with S/N below 100 are in single precision (with a limit of 1e4, solves to 1e-9 take
twice the iterations). Old and new, 1.4' beam, PCG to 1e-6 at phi = 0:

| | set-up | blocks | iterations |
|---|---|---|---|
| `EB`, 30 degrees, lmax 3000, 6 muK-arcmin in T, one cut | 26 -> 7 s | 2.5 -> 0.5 GB | 1 -> 5 |
| `EB`, 20 degrees, lmax 2000, 5 muK-arcmin, one cut | 1.7 -> 1.2 s | 0.22 -> 0.09 GB | 1 -> 5 |
| `TEB`, 15 degrees, lmax 2000, 5 muK-arcmin, rectangle | 3.1 -> 2.5 s | 0.42 -> 0.27 GB | 4 -> 4 |
| `T`, 30 degrees, lmax 3000, 6 muK-arcmin, rectangle | 9.7 -> 10 s | 1.25 -> 1.16 GB | 2 -> 2 |
| `EB`, 45 degrees, lmax 3000, 6 muK-arcmin, rectangle | 58 s | (17 estimated) -> 3.4 GB | 7 |

MAP runs with one cut apply the strips about 1.5 times more often and take the same time to 10% more.

Open: real cos/sin strip blocks and HODLR for boxes with lmax * box above about 2500; the same algebra on the sphere, with the ring sweep
as the global part; stage 5.

## 0d. `cg_method="auto"` for polarization alone, and the number of MAP iterations

**Depth variation without a cut.** By (a) of Sec. 2 the isotropic preconditioner bounds the condition number by the ratio R of
the largest to the smallest weight, at any S/N. Whole `EB` MAP runs of 8 iterations (1 thread, other jobs running;
n = 160, 10 deg, 2' beam, lmax 1500, lmax_unl 2000 unless given; the final objective J agrees except in the 0.3
muK-arcmin row, where neither method always converged):

| R, noise in T | `"whitened"` | `"delens"` |
|---|---|---|
| 1, 1 muK-arcmin | 2.3 s | 5.4 s |
| 10, 1 | 5.4 s | 20.5 s |
| 100, 1 | 7.4 s | 18.4 s |
| 1000, 1 | 13.9 s, 1 solve not converged | 23.9 s |
| 30, 5 | 0.9 s | 1.9 s |
| 1000, 5 | 1.3 s | 1.7 s |
| 30, 0.3 | 19 s, 9 solves not converged | 115 s, 7 not converged |
| 30, 1, lmax_unl = lmax | 1.7 s | 12.5 s |
| 30, 1, lmax 2500, n = 256 | 10.4 s | 101.5 s |

So "auto" takes `"whitened"` for R < 100. With a patch edge, holes or apodization (R infinite) it does not converge in 200
iterations at 1 muK-arcmin, where `"delens"` takes 3 to 6 s a solve; `"dual_fcg"` needs a sixth of the iterations but 5 to 50 s.
A cut along one direction is the exception, as one set of strip blocks describes it: `"dual_fcg"` takes 5, 9 and 31 s for `EB` MAP
runs of 8 iterations with 5, 2 and 0.7 muK-arcmin in T, against 10, 27 and 117 s with `"delens"` (9, 13 and 67 s against 10, 23 and 131 s
with 15 holes; n = 256, 15 deg, 2' beam, lmax 1500, lmax_unl 2000, 2 threads), so "auto" takes it there. On the sphere every iteration costs
transforms that dominate, so fewer iterations win and deep `EB` always uses `"dual_fcg"`.
The S/N in the rule uses the typical peak weight, so that a few very deep pixels do not change the choice.

**L-BFGS on deep polarization** (1.4 muK-arcmin polarization noise, 1' beam, lmax 1000) takes 24 (`EB`) and 32 (`TEB`)
iterations to a gradient of 1e-3 of the first. What was tried changes this by little: 12 or 30 stored pairs instead of 6 (+1),
the curvature of the iterated forecast in H0 (-2 to -4), and a scaling of H0 per band of L from the stored pairs (-1 to -2,
none of it adopted). The rate, about 0.8 per iteration once started, is that expected of conjugate gradients on a Hessian whose
off-diagonal part is a random matrix with about as many data modes as lensing modes, which no scaling in L can
remove. After 11 iterations the correlation with the input at L = 200-600 is within 0.0014 (`EB`) and 0.004 (`TEB`) of the final
one, although phi still differs from the maximum by 6-14% and 7-21% (rising with L); fewer iterations are therefore enough if the
simulations that calibrate the estimate use the same number.

## 0e. Tiles on the sphere (`iterative/curvedtiles.py`)

**Why.** With ring blocks alone irregular masks fail. `T`, nside 128, lmax 250, 10 muK-arcmin, 90' beam: a straight cut
|b| > 20 deg takes 5 iterations, the same cut with a wavy edge does not converge in 600, and at a lensed `phi` it fails too,
since the perturbation solver needs an accurate `phi = 0` solution. The residual is misleading there (7e-5 with an error of 0.2).

**What did not work.**
- Ring blocks swept around tiles (the flat-sky scheme): the count grows with resolution (8e-5 after 60 iterations at
  nside 64, 4e-2 at nside 128). A diagonal smoother with coarse levels does not.
- The flat-sky tile inverse 1 - U^T F U: it assumes an exact quadrature and fails at nside 128. Z^T A Z, with the observed
  pixels around the tile summed explicitly, has no cancellation.
- Restricting the kernels to l >= 2 (long-range tails; eigenvalues of 1e6). l = 0, 1 are given the variance of l = 2 and
  projected out exactly with four extra vectors.
- Coarse levels on a grid just fine enough for their band: the quadrature of the mask edge gives eigenvalues of 60; twice
  the resolution gives 4.
- Interior term localized in the whitened field: leaks signal into the data (1e4). Localized in the signal and
  high-passed it does not.
- Resampling the map to the grid of the tiles: 219 iterations instead of 55 for `TEB` on a Gauss-Legendre map. The operator
  uses the map itself, and the tile matrices its own points when it is that sparse (123).
- Large tiles: with cells of 5 pi / lmax instead of 3.5 (rounded up to powers of two) the memory at nside 2048 is about ten
  times larger for about the same iterations.

**S/N at the cut.** The sharp end of the band gives the tiles side lobes that couple distant ones in proportion to the
S/N at lmax. Above an S/N of 300 the tile functions are therefore tapered from 0.8 lmax. The S/N at a cut of 3000 is about 5 for
6 muK-arcmin and 1.4'.

**The tail of K1.** An independent review found why the first version was slow at high S/N: K1 has a weak tail, and Z^T A Z missed
its energy at the observed pixels beyond the neighbourhood of the tile that is summed. Included as an isotropic positive kernel,
f_sky times the square of the tail in l space, it needs no more pixels (the neighbourhood could be reduced from 8 to
5 pi / lmax). `T`, nside 256, lmax 500, 12' beam, 3000 holes, iterations to 1e-5 before and after: 60 and 40 at an S/N of 262 at the
cut, 182 and 99 at 2140. At 1.7e4 neither converges.

**Modes kept in a tile.** Eigenvalues of D^(1/2) K0 D^(1/2) above 0.4 suffice for polarization (0.1 costs 65% more memory for the
same 12 iterations). For `T` they do so only when the S/N varies little over the band: with an S/N of 5 at the cut
but 1e6 and more at low l, 0.4 needs 118 iterations at nside 256 and 82 at nside 2048, and 0.1 needs 64 and 54, for 15% to 30% more
memory. Small maps show this only with a beam that leaves the same S/N at the cut as the large map (6 muK-arcmin, 46.6' at
lmax 500).

**Softening of the interior term** (`SOFT`). For polarization 0.02 was too small, which showed only on deep maps: `EB`, nside
1024, lmax 2000, 2 muK-arcmin: 89 iterations, and 27 with 1, the value of `T`. At nside 256 (lmax 500, 12' beam) 134 and 65 at 1
muK-arcmin, 71 and 36 at 2, but 12 and 14 at 8. A value of 3 is worse for both. The other settings change little there
(modes kept 0.1: 56 to 53).

**Storage.** The factors are 8-bit integers with a scale per mode: the same counts as with 16 bits wherever it converges.

**Choice between tiles and ring blocks** (`_ring_blocks_fail`). The misfit in area used first chose wrongly in nine cases that the
review found: ring blocks that do not converge or are very slow for a rectangle, three cuts, two cuts with a hole of 12 deg, a cut
with waves of 1.5 or 2.5 deg, separate caps with holes of 8 deg and `TEB` with another mask for P; and tiles without need for two
maps of varying depth without a mask. What matters is whether a masked region that the ring blocks do not describe can hide
a mode, i.e. contains a circle of radius pi / l. For two cuts the sweep over the axes keeps an advantage for polarization (31
iterations and 0.9 s against 64 and 10 s, nside 64), for apodized edges, and above an S/N of about 3000 at the cut, where
the tiles fail (`T`, apodized, nside 32, S/N 1e4: 81 iterations against no convergence in 150); for `T` with sharp edges
at lower S/N the tiles take half its iterations (39 against 69 at an S/N of 10, nside 64).

A second review found six more kinds of mask with a poor choice, each reproduced (iterations of the choice before and now):
holes in a tilted, apodized cut (the hole correction only works about the z axis of the map; no convergence, 36); apodized
clouds of 6 and 10 deg in a cut (no convergence, 37 and 42); two caps 159 deg apart, which were taken for a
single cut because the test for coaxial patches allowed 25 deg (now 10; no convergence, 5); `T` with sharp cuts (148, 44); small holes
between two cuts for polarization (tiles 7 times slower in all than the sweep) and at a high S/N at the cut (no convergence,
201 with the sweep). Apodized holes also failed with the ring blocks, since only pixels of zero weight
counted as part of a hole. A hole now is a connected region below 0.3 of the median weight of the ring that contains pixels
below 0.03 of it (`_hole_pixels`); a threshold alone also took scan-strategy depth variation for holes, with up to 8 times
the set-up time and twice the iterations. The ring profile is that of the pixels outside the holes. With up to 400 modes a hole
(before 64), an apodized hole of 8 deg at lmax 256 takes 14 iterations (before 150). Ring blocks need 4 to 11 iterations for sharp holes of
radius 14 pi / l, about 400 modes, and more than 100 at 18 to 20 pi / l, where the tiles take 23, hence the limit of 14 pi / l.

**Depth.** Variations by a factor of up to 4 inside the footprint change the count by one or two (`EB` 12 to 13, `T` 40 to 42).

**Against ring blocks** (first version). `T`, nside 64, lmax 120, irregular mask, iterations (error) for tiles and for ring blocks: 360 (2e-4) and 360
(0.2) at 10 muK-arcmin, 66 and 360 (2e-3) at 100, 17 and 119 at 1000, 10 and 26 at 5000. A lensed `T` solve takes 2 outer
iterations and 4 s; with ring blocks it is not converged after 30 and 60 s.

**Realistic sizes.** SO-like mask (irregular edge, `fsky` 0.44, 3000 holes), 4 cores, 15 GB, tolerance 1e-5:

| nside, lmax, muK-arcmin, beam | fields | S/N of `T` at lmax | set-up | iterations | s/iteration | peak memory |
|---|---|---|---|---|---|---|
| 2048, 3000, 6, 1.4' | T | 5 | 84 s | 54 | 7.8 | 6.0 GB |
| 2048, 3000, 6, 1.4' | EB | | 64 s | 14 | 9.6 | 7.7 GB |
| 1024, 2000, 2, 1.4' | EB | | 60 s | 27 | 4.8 | 3.5 GB |
| 2048, 3000, 6, 1.4' | TEB | 5 | 141 s | 53 | 18 | 11.7 GB |
| 1024, 2000, 6, 1.4' | TEB | 105 | 76 s | 53 | 7.8 | 4.7 GB |
| 2048, 1000, 10, 3' | TEB | 680 | 55 s | 68 | 4.5 | 7.9 GB |
| 256, 500, 40, 12' | TEB | 262 | 10 s | 40 | 0.47 | 1.1 GB |
| 1024, 500, 40, 12' | TEB | 262 | 15 s | 39 | 1.1 | 2.5 GB |

The last two lines show that pixels much smaller than the band needs do not change the count. MAP reconstruction from `EB`, nside
512, lmax 1000, 3 muK-arcmin, 3' beam: 16 minutes for 3 iterations with 4 mean-field simulations, 4-7 outer iterations per lensed solve;
the correlation with the input rises from 0.832 (QE) to 0.869 at L = 30-150 and from 0.740 to 0.787 at L = 150-400.

**Precision.** The maps of the tiles and of the interior term, and all maps of polarization, are in single precision without a
change in the count. The operator of the `T` levels (its transforms) is not: single precision costs 10% more iterations at 40
muK-arcmin and stalls at an S/N of 1e4 at the cut.

**Tried and not used.** An independent scan of all constants (irregular masks, nside 256, lmax 500; `T` with an S/N of 4 and 5000 at
the cut, `EB` at 1 and 2 muK-arcmin) found no combination with clearly fewer iterations. Two steps with F before and after the tiles on the
finest level give 27 iterations instead of 36 for `EB` at 2 muK-arcmin, but the same time (26 and 27 s), and 62 instead of 65 for `T` at
6 muK-arcmin (31 and 28 s). Steps of 1.3 F save 10% of the `EB` iterations and none for `T`, and leave little margin below the
limit of 2 for the largest eigenvalue of F A on coarse grids. At a high S/N at the cut the slowest modes are those near
lmax deep inside the mask, which the taper of the interior term leaves out; without it that term leaks into the observed area.

## 1. Where the two skies stand

| | sphere | flat box |
|---|---|---|
| `phi = 0`, cuts along one axis | per-m ring blocks (HODLR), about any axis | strip blocks (dense), along a pixel axis or a diagonal |
| two cuts, separate patches | two-axis sweep with corner term; block-Jacobi | two-strip sweep; tiles for patches |
| any other footprint | multilevel tiles (`curvedtiles.py`) | tiles between the strips (`flatstrip.py`) |
| compact holes | low-rank correction about the z axis, otherwise tiles | left to CG if small, otherwise tiles |
| lensed `phi`, `T`/`TEB` | perturbation FGMRES about the cached `phi = 0` solution | the same |
| lensed `phi`, deep masked `EB` | the same | `"delens"` (cheap iterations), `"dual_fcg"` for one cut |
| depth variation without a mask, deep `EB` | `"dual_fcg"` | `"whitened"` |
| mean-field simulations | batched (`solve_zero_batch`) | batched |
| cap of the block memory | `ring_lmax` | none (up to 0.7 GB for `TEB` on 15 degrees at n = 512, lmax 3000; 3.4 GB for `EB` on 45 degrees) |

Before this work the flat sky had none of the blocks: it failed on the patch edge (over 2000 iterations at 3 muK-arcmin), and
separately on depth variation (about 1900). Sections 2 to 4 are the plan made at that time.

## 2. Three results from the prototypes

**(a) Depth variation is an artefact of the dual preconditioner, not a hard problem.** For any reference weight
$w_{\rm ref}$ with $r_{\min} \le w / w_{\rm ref} \le r_{\max}$ on the observed pixels, write $W = D\,W_{\rm ref}$
($D^2 = w/w_{\rm ref}$). Then

- harmonic (whitened) form: $A = I + K^\dagger D^2 K$ with $K = W_{\rm ref} P B S^{1/2}$ lies between
  $I + r_{\min} K^\dagger K$ and $I + r_{\max} K^\dagger K$, so the exact reference inverse gives
  $\kappa \le \max(1, r_{\max}) / \min(1, r_{\min})$;
- dual form: $A = I + D (K K^\dagger) D = D\,(K K^\dagger + D^{-2})\,D$, so
  $M = D^{-1} (I + K K^\dagger)^{-1} D^{-1}$ gives the same bound, on observed pixels (the dual vector is zero on
  masked ones).

Both hold at any S/N and any `phi`, on either sky. The present `_make_dual_woodbury_static` is instead
$I - \tilde\alpha P Q P^\dagger \tilde\alpha$ with $\tilde\alpha = D \le 1$ *inside*: an SPD Woodbury form, but not
the inverse of anything close to $A$ where $\tilde\alpha < 1$ and the signal dominates. Measured:

| unmasked box, depth varying by 2.3, `T`, 3 muK-arcmin, 4' beam, lmax 1500, n = 256, 15 deg | `phi = 0` | lensed `phi` |
|---|---|---|
| package `"data"`, `prec="iso"` | 1500, not converged (7.5e-4) | 400, not converged |
| package `"data"`, `prec="twolevel"` | 1097 | 391 (29 s) |
| package `"whitened"`, `prec="iso"` | **16** | 300, not converged (residual 5) |
| `"data"` with $D^{-1}(I - P Q P^\dagger)D^{-1}$ (`proto_flat_congruence.py depth`) | **9** (0.1 s) | **12** (0.3 s) |

The lensed solution changes by 4e-7 when the tolerance is tightened to 1e-9. With the same change, point-source
holes take 398 / 257 iterations (the package does not converge in 1500 / 400), a sharp square patch 1246 / 342, and
a patch apodized to zero is not helped (the ratio is unbounded): those need (b) and the hole correction. On the dense
boxes the count follows the bound (9 at a ratio 2.3, smooth or random per pixel; 30 at a ratio 20).

**(b) The edge is solved by the two-strip sweep.** On dense boxes (`T`, uniform-depth square covering 0.6 of each
side, exact strip inverses $B_x$, $B_y$ for the weights $1_X(x)$ and $1_Y(y)$, symmetric multiplicative sweep
$B_x \to B_y \to B_x$, PCG to 1e-6):

| | isotropic | one strip | sweep x, y, x | additive |
|---|---|---|---|---|
| n = 32, 3 muK-arcmin (C/N at cut 310) | 619 | 469 | **15** | 27 |
| n = 48, 3 muK-arcmin | 1359 | 991 | **17** | 28 |
| n = 48, 1 muK-arcmin | > 1500 | > 1500 | **31** | 55 |
| n = 32, 3 muK-arcmin, square with six 2 x 2 holes | 826 | 504 | **17** | 31 |

A strip alone is solved exactly by its blocks (one iteration). No corner term was used; the growth with S/N (17 to
31) is where the sphere needed one. These boxes are small (800 modes): the count at production size is the first
thing to measure in stage 2.

**(c) The strip block is cheap and exact.** With $w_{\rm ref}(x)$, Fourier modes of different $l_y$ decouple, and
the noise coupling in $l_x$ is the same circulant for every $l_y$; there is no quadrature error (unlike HEALPix
rings). Pairing $\pm l_y$ gives one real symmetric block per $l_y \ge 0$ in the $\cos/\sin(l_x x)$ basis, applied to
the real and imaginary parts alike, exactly as one m-block acts on $a_{\ell m}$. With $R = l_{\max}\,{\rm box}/2\pi$
the dense blocks need about $21 R^3$ bytes and $\pi R^4/2$ flops to factor (half and a quarter with the parity split
of a symmetric profile):

| box, lmax | R | dense memory | factor |
|---|---|---|---|
| 15 deg, 1500 | 62 | 5 MB | ms |
| 15 deg, 3000 | 125 | 41 MB | < 1 s |
| 30 deg, 3000 | 250 | 330 MB | seconds |
| 60 deg, 3000 | 500 | 2.6 GB | tens of seconds; use HODLR |

So dense Cholesky covers almost all flat use, and the HODLR path is only for the largest boxes.

## 3. Stages

Each stage is usable alone and has an acceptance test on the README case (15 deg box, n = 256 or 512, 4' beam,
lmax 1500, `T` then `TEB`), at `phi = 0` and at a lensed `phi`.

**Stage 0. Congruence form of the dual preconditioners (both skies; small).**
`_make_dual_woodbury_static` and `_make_dual_woodbury_delens` become $D^{-1}(\cdot)D^{-1}$ on observed pixels with
the same inner $I - P Q P^\dagger/\lambda_q$ (still SPD for $\lambda_q \ge \|P\|^2$, so the HEALPix argument is
unchanged). To settle by test:
- 2 x 2 Stokes weights ($D$ is then the per-pixel 2 x 2 square root; `_alpha_P` already holds it);
- the floor for faint pixels: $D^2 \ge 1/\kappa_0$ with $\kappa_0$ about 10 to 30, which leaves apodized borders to
  the strip profile of stage 1;
- whether `_DualLowLSqrt` still helps once the form is right (the 9 / 12 iterations above are without it);
- `"delens"` on deep flat `EB`, and curved `"data"`, `_DisjointCapPrecond.apply_dual_bj` and the CG-Woodbury
  fallback, which all use the static form.
Acceptance: the unmasked 2.3 depth box in at most 15 iterations at both `phi`; no regression in
`tests/test_iterative_masks.py` iteration counts. Then `cg_method="auto"` no longer needs a separate rule for
unmasked variable depth.

**Stage 1. `_StripBlockPrecond`: the flat ring block.** Harmonic, in data-band space, with the interface of
`_RingBlockPrecond` (`apply_dat`, `apply_dat_batch`, `apply_batch`, `factor_nbytes`, per-field caps).
- Reference profile along x or y: the mean of $w$ over observed pixels of each column, chosen by (a) to minimize
  the spread of $w / w_{\rm ref}$ rather than as a plain mean that counts masked pixels.
- Blocks from the factor form $A = I + F^\top F$, $F = w_{\rm ref}^{1/2}(x)\,[\cos, \sin](l_x x)\,s(l_x, l_y)$, the
  same form `_hodlr_factor(F_list, snr_vec)` takes, so the dense and HODLR paths, the packed forest and `_hodlr.c`
  are reused unchanged. Parity split when the profile is symmetric about its centre (the N-S parity of the sphere).
- Polarization: $Q \propto \cos 2\varphi_l$, $U \propto \sin 2\varphi_l$ columns. Start as the sphere does (E and B
  blocks apart, TEB through the per-mode congruence); the joint E-B block is affordable here (twice the size) and
  is worth testing, since the sphere could then copy it.
- Lensed covariance through `_CongruenceRingPrecond`, unchanged.
Acceptance: a strip of any profile (sharp or apodized) at `phi = 0` in a few iterations, at 1 muK-arcmin too.

**Stage 2. Rectangular patches: the two-strip sweep.** `_MultiAxisRingPrecond` already is the sweep over
approximate inverses $B_k$ with damping; split off its combinator from the curved set-up and give it the two strip
preconditioners. Detection is trivial on the box (bounding rectangle of the observed pixels; separable fit
$w \approx a(x) b(y)$, with (a) covering the remainder). Measure at production size before adding anything:
iterations against R and S/N, separable apodization, and only then the corner term ($Z$ = low-l modes localized at
the four corners) if 1 muK-arcmin needs it.
Acceptance: uniform square patch at 3 muK-arcmin in at most 30 iterations (now over 2000).

**Stage 3. Holes.** The hole Woodbury is algebra on top of any reference inverse: columns
$U = S^{1/2} B P^\dagger \Delta w^{1/2} e_p$, capacitance $I - U^\dagger M U$. Move it (per-pixel form, per-hole KL
basis, clustering) out of `_RingBlockPrecond` into a class that takes the reference `M` and a column generator;
the flat generator is an FFT, and the KL kernel is the FFT of $C b^2 / (1 + C b^2 w)$ in place of the Legendre sum.
Acceptance: the README hole case (200 iterations) in at most 20; holes on a patch as in the last row of 2(b).

**Stage 4. Lensed `phi` and mean fields.** The perturbation FGMRES is written in harmonic data space with a
reference solve $G^{-1}$ and never refers to the geometry: lift the `curved` condition once stage 1 provides
$G^{-1}$, with the `phi = 0` cache, the delensing correction for polarization and `solve_zero_batch` for the
Monte Carlo mean field. The flat inner capped PCG then goes.

**Stage 5. One structure for both skies** (can run alongside 1 to 4).
- `wiener.py` (5760 lines) into modules: block factorization (HODLR, forest, C calls), symmetric-reference
  preconditioner with two geometry back ends (ring: Legendre tables, rotation, ring quadrature; strip: cos/sin
  tables), hole Woodbury, Schwarz and block-Jacobi combinators, dual solvers, perturbation solver.
- `op.is_curved` in place of the repeated `np.issubdtype(op.ells("dat").dtype, np.integer)`.
- One `cg_method="auto"` rule for both skies, by S/N at the cut and at the peak, then by footprint class (uniform;
  variable depth; one symmetric reference; two; holes; other).
- README: replace the "no counterpart" paragraph as stages land.

## 4. Schemes useful to both skies

1. **The reference-weight bound** (2a) as the rule for the whole family: a footprint is easy when some reference
   with an exact inverse keeps $w / w_{\rm ref}$ bounded on the observed pixels; where the ratio drops to zero on a
   compact set use the low-rank correction; where it does so on an extended set add a second reference and sweep.
   On the sphere this gives the choice of the ring profile under scan-strategy depth variation, and tells in
   advance which footprints will be slow (now a warning after the fact).
2. **Sweeps over several symmetric references.** On the box any lattice direction $(p, q)$ gives exact blocks, so
   $(1, \pm 1)$ strips give octagons for rounded patches; on the sphere, more than two axes. Whether the count
   stays small with three or four references is untested.
3. **The flat box as the test bed.** Strip blocks are exact and take milliseconds, so the corner term, the joint
   E-B block, the faint-pixel floor and hole bases can be developed there on dense problems and then ported.
4. **Not proposed again:** Ritz deflation, messenger fields, nested multigrid and pixel-space Laplacians were
   tested and rejected (`iterative_map_p6_masks.md`, Sec. 3.3). The depth-binned prototype is superseded by (a).

## 5. Not yet tested

Polarization and `TEB` for (a) and (b); (a) on HEALPix; the sweep beyond 800 modes and with apodized or
non-rectangular patches; holes together with strip blocks in the package; a disc patch (polar blocks about its
centre do not fit the Fourier band and are not planned).
