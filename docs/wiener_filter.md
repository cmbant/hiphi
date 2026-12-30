# Wiener filter methods and preconditioners

Each iteration of `MAPLensing` solves for the Wiener-filtered CMB by conjugate gradients. The method and preconditioner
are chosen automatically (`cg_method="auto"`, `prec="auto"`), and `mp.describe()` says which are used. This page is for
understanding or overriding the choice. Derivations and tests are in `dev/masked_filter_notes.md` and
`dev/masked_filter_flat_and_tiles.md`.

## Choice of method

For isotropic noise, when the largest C_lensed / N at the cut of the used T or E data exceeds 30: `"delens"` (in data
space, preconditioned with the lensing by `phi`) if polarization is used, or `"data"` (with the isotropic `(C_lensed +
N)^-1`) for T alone. Otherwise `"whitened"`, in the unlensed frame.

For pixel noise:

- flat-sky `"EB"` with every pixel observed to at least 1% of the peak weight (smooth depth variation, no cut):
  `"whitened"`, 2 to 10 times faster there than the two dual methods;
- other shallow data: pixel-space dual `"data"` (peak-depth Woodbury with an exact low-l block);
- other deep flat-sky `"EB"`: `"dual_fcg"` with strip blocks for a cut along one direction without large holes (2 to 4
  times faster there), and the Jacobian-weighted delensing dual `"delens"` otherwise;
- high-S/N flat-sky `"T"`/`"TEB"`: `"dual_fcg"` with strip-block and tile preconditioners (below);
- high-S/N curved `"T"`, `"TEB"` and `"EB"`: `"dual_fcg"` (for `"EB"` on HEALPix maps with `lmax_dat > 2 nside`,
  `"whitened"` if `lmax_unl = lmax_dat` and otherwise `"delens"`) with a per-m ring-block preconditioner
  (`prec="multigrid"`/`"ring"`), also for beam-limited `T`/`TEB` cuts (ring-block `"whitened"` CG is equivalent at `phi
  = 0` for one mask axis, but needs 100+ iterations, or fails, at a lensed `phi`). HEALPix maps need `nside` of at least `lmax / 2` there
  (above 2.5 `nside` the solver warns), and an unmasked constant depth on HEALPix is treated as pixel noise, since its
  quadrature is not exact.

The methods stop on different norms, so times at the same `cg_tol` do not compare them. For a survey mask of 40% of the sky with
uneven depth, the time to an error of 0.16% in the gradient at `lmax=1000` (`TEB`, S/N per mode of 0.3 and 8 at `lmax`)
is 1.6 times longer with `"data"` than with `"whitened"` at `phi = 0`, but 1.4 times shorter for the first at a lensed `phi`,
where most of the time of `run()` goes. For deep `EB` at `lmax=400`, `"dual_fcg"` takes 1.7 times longer than
`"whitened"` at `phi = 0`, and is 2.5 times faster at a lensed `phi`. For small problems with many mean-field simulations `"whitened"` can be faster overall, and is worth trying.

`prec="iso"` is the isotropic preconditioner, which does not converge for sharp masks at high S/N. The solver warns when
the Wiener filter does not reach `cg_tol`.

## Masks on the sphere: ring blocks

The ring-block preconditioner factors the azimuthally averaged noise coupling per m, with dense blocks at low l and a
hierarchical low-rank (HODLR) factorization above. Each field gets its own multipole cap, covering all multipoles with
C_l/N_l > 2 up to `lmax_dat`; `ring_lmax` (an `int`, a `(l_T, l_P)` tuple or a dict) caps them to save memory. Masks
that are axisymmetric about some axis, including tilted cuts, use one ring-block axis. If it is the axis of the map,
compact holes are added through low-rank Woodbury corrections; a hole includes its apodized edge, up to 0.3 of the
typical weight of the ring, but at least 10% of its pixels must have less than 0.03 of it, so that moderate variations
of the depth do not count (spin 0 for `T`, and pure-E spin 2 for `Q`/`U` when the holes are deep and resolved; large
HEALPix hole masks automatically switch to an orthonormal per-hole Karhunen-Loève low-rank basis with
colatitude-clustered capacitance preserving cross-hole ring coupling). Two intersecting circular cuts, such as a tilted
declination band intersected with a Galactic cut, use a two-axis multiplicative Schwarz sweep (with a corner correction
for high-S/N `T`/`TEB`), and 2-6 separate roughly circular patches use a block-Jacobi preconditioner. For eligible
curved ring solves with full-rank reference covariance and zero beam below multipole 2, at lensed `phi`, `"dual_fcg"`
solves for the perturbation about the `phi = 0` solution by restarted flexible GMRES, with the `phi = 0` solution cached
per data map (seeded by `qe_start`) and, for polarization, a delensing correction to the preconditioner. At `phi = 0`,
Monte Carlo mean-field simulations (`mf="hybrid"`/`"mc0"`) are batched through the shared ring-block operator. Apodizing
rotated cuts by 1-2 degrees avoids a HEALPix pixel-staircase slowdown.

## Masks on the sphere: tiles

Masks of any other shape (survey footprints with irregular edges, Galactic masks that follow the emission) use the
multilevel tile preconditioner of `iterative/curvedtiles.py`. Overlapping tiles a few wavelengths `2 pi / lmax` across,
along the mask edges and over the holes, solve for the signal that the data leave undetermined there, from the
correlation functions of the signal; a smooth projection does the same deep inside the mask, and larger scales are left
to the same problem at half the resolution, down to a dense matrix at `l <= 48`. `prec="multigrid"`, which `MAPLensing`
selects by default at high S/N (`WienerFilter` does not: pass it there), takes it when the mask has regions that the
ring blocks do not describe and that contain a circle of radius `pi / l`, with `l` the highest multipole with `C_l/N_l >
2`: edges that wave by more than that, holes in a tilted cut or between two cuts, separate patches with holes. Round
patches get ring blocks each; if they are within 10 degrees of a common axis, but not to that accuracy, only with S/N
above 1000 at the cap of the blocks and less than half of the sky observed, as this needs more memory than the tiles.
Holes in a cut about the axis of the map stay with the ring blocks up to a radius of `14 pi / l` and about 3000 modes in
all. The two-axis sweep is also replaced for `T` with sharp edges, and for all fields from `l = 1000`, where it needs
much more memory, but not if the S/N per mode at the cap of the blocks is above 3000, where the tiles are slow or fail;
in that case, and for polarization alone, masked regions that the blocks do not describe are allowed up to a radius of
`2 pi / l` (`pi / l` for a cut about the axis of the map). Variations of the depth without masked pixels are left to the
ring blocks. `prec="tiles"` always uses it (if there are masked pixels or varying depth) and `prec="ring"` never;
`ring_lmax` caps it as it caps the ring blocks. It needs beams and spectra without zeros between `l = 2` and the cap, no
signal in `T` below `l = 2`, and no T-B or E-B correlation; without these a warning says that an irregular mask is left
to the ring blocks. `Q` and `U` enter by their mean weight only, so that very unequal weights cost iterations. The
set-up time and memory grow with the length of the edges in units of the smallest wavelength. On 4 cores, for a
footprint with an irregular edge (`fsky` 0.44) and 3000 holes at nside 2048, 6 muK-arcmin in `T` and a 1.4' beam, to a
tolerance of 1e-5:

| `phi = 0` solve, `lmax_dat=3000` | set-up | iterations | solve | peak memory |
|---|---|---|---|---|
| `T` | 1.5 min | 54 | 7 min | 6 GB |
| `EB` | 1 min | 14 | 2 min | 8 GB |
| `TEB` | 2.5 min | 53 | 16 min | 12 GB |

The number of iterations grows slowly with the S/N per mode of `T` at `lmax_dat`: 53 at 5 and at 100, 68 at 700, about
100 at 2000; at 2e4 it does not converge. With such an S/N at the cut, raise `lmax_dat` towards the beam scale. For `EB`
the depth matters: 27 iterations at 2 muK-arcmin in `T` (nside 1024, `lmax_dat=2000`, 1.4' beam).

## Masks on the flat sky: strips and tiles

On the flat sky `"dual_fcg"` handles any footprint, holes, apodization and depth map with two kinds of block
(`iterative/flatstrip.py`), chosen automatically. *Strip blocks* are the counterpart of the ring blocks: for a weight
that depends on one pixel axis (or one diagonal) only modes along that axis couple, and each block, over T, E and B
together, is inverted exactly (up to modes of S/N below 0.1 in power, which are left out); a patch bounded along both
axes (a rectangle or a diamond) uses the two strips of its peak weights in a symmetric sweep. When the strips leave out
part of the unobserved area (more than 5% of the bounding rectangle, or a hole of radius above 2 pi / l, with l the
highest multipole of S/N above 1), overlapping square *tiles* of pixels around the edges and holes are added between the
strips. Smaller holes and moderate depth variation are left to the conjugate gradients, which they slow little. At a
lensed `phi` the solver is the perturbation FGMRES about `phi = 0` of the sphere. On a 15-degree box (n = 256, 4' beam,
lmax 1500, tolerance 1e-6, four cores):

| footprint | fields, depth | set-up | `phi = 0` | lensed `phi` |
|---|---|---|---|---|
| sharp rectangular patch | `T`, 3 muK-arcmin | 0.5 s | 41 iterations, 0.5 s | 8 outer, 1.4 s |
| the same | `T`, 1 muK-arcmin | 0.5 s | 96, 1.2 s | 8, 3 s |
| the same | `TEB`, 3 muK-arcmin | 3 s | 40, 1.6 s | 15, 8 s |
| disc | `T`, 3 muK-arcmin | 4 s | 51, 1.5 s | 8, 4 s |
| the same | `T`, 1 muK-arcmin | 4 s | 106, 3 s | 8, 7 s |
| the same | `TEB`, 3 muK-arcmin | 14 s | 58, 5 s | 15, 22 s |
| irregular outline and island, 30 holes, depth varying by 2.3 | `T`, 3 muK-arcmin | 16 s | 71, 2.3 s | 8, 6 s |
| annulus | `T`, 3 muK-arcmin | 17 s | 74, 2.8 s | 8, 12 s |

The set-up (for the unlensed and the lensed covariance) is done once per `MAPLensing`. The strip blocks are dense: 11 MB
for `T` and 40 to 95 MB for `TEB` at this size, growing as the cube of `lmax * box` (1.7 GB for `EB` on a 45-degree box
at 6 muK-arcmin and lmax 3000; twice this without a C compiler, when the solves also take 2 to 3 times as long); the
tiles take 30 to 160 MB, growing with the length of the edges. For `T` on a disc at n = 512 and lmax 3000 the solves
take 66 iterations (8 s) and 20 outer iterations (40 s). `prec="iso"` selects the earlier pixel-dual solver, which does
not converge on high-S/N patches. Deep `"EB"` on a patch bounded along both axes keeps `"delens"`, whose iterations are
cheap on the flat sky: it takes several times more of them but less time at a lensed `phi`. At `phi = 0`, mean-field
simulations are batched as on the sphere.

## Small patches

With `cap=True` the filter solves for the data vector on the curved sky, with one of two approximate preconditioners
(`prec="cap"`):

- `iterative/capflat.py`: the same system, with the lensing by the present `phi`, on the plane of the stereographic
  projection, solved by conjugate gradients with 2D FFTs. The mask, the depth and the positions of the pixels can be
  anything. It is used for polarization, and for the temperature where the next one does not suit.
- `iterative/caprings.py`: exact inverses of the covariance between the observed rings, one matrix for each order `m`.
  It is used for the temperature in round patches, also with holes and varying depth, and for polarization in larger
  patches with a high S/N at `lmax`, where the plane is not accurate enough.

One solve at a lensed `phi` for a rectangle with 30 holes and uneven depth, to a tolerance of 1e-5 on one thread (it
depends on the holes and the edge):

| fields, noise | `lmax` | area | iterations | time |
|---|---|---|---|---|
| `EB`, 4 muK-arcmin | 1000 | 55 deg^2 | 11 | 3 s |
| `EB`, 1 muK-arcmin | 1000 | 55 deg^2 | 22 | 13 s |
| `EB`, 5 muK-arcmin | 3000 | 50 deg^2 | 4 | 10 s |
| `EB`, 1 muK-arcmin | 3000 | 50 deg^2 | 5-10 | 35-60 s |
| `EB`, 5 muK-arcmin | 4000 | 50 deg^2 | 5 | 16 s |
| `T`, 4 muK-arcmin | 1000 | 55 deg^2 | 20-40 | 30 s |
| `T`, 5 muK-arcmin | 3000 | 50 deg^2 | 10-30 | 3 min |
| `TEB`, 4 muK-arcmin | 1000 | 55 deg^2 | 25 | 90 s |

A round patch of 4 deg^2 takes 2.5 s (`EB`, 5 muK-arcmin, `lmax=3000`). A whole reconstruction with `run()` (20
iterations) takes 40 s for the first and 3 minutes for the third of these cases. The temperature is slow for such a
mask, since its S/N is up to 1e6 at low `l` and the unobserved area then needs many iterations; round masks take a few
seconds. The simulations of the mean field at `phi = 0` are filtered in parallel, one on each thread.

The solution agrees with that for lensing of the full sky to 0.2% for a patch of 3 deg^2 at `lmax=1000`, with the
default margin of 3 degrees there (1.5 degrees from `lmax=2000` for a small beam). For 5 muK-arcmin, a 1.4 arcmin beam
and `lmax=3000` the effect of the margin on the lensing gradient is below 1% of the noise at L > 60, and 2-6% at L =
2-20.
