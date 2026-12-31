# Wiener filter methods and preconditioners

Each evaluation of the MAP gradient needs the Wiener-filtered unlensed CMB and the inverse-variance filtered
residual. For pixel data, write the observation as $d = P B D X + n$, where $D$ lenses the CMB, $B$ applies the
beam and $P$ makes the pixel maps. With $S=C^{1/2}$ for the unlensed covariance $C$, $W=N_{\rm pix}^{-1/2}$
and $K=W P B D S$, there are two equivalent systems.

| Space | Equation | Outputs |
|---|---|---|
| Whitened harmonics | $(I+K^T K)u=K^T Wd$ | $X_{\rm WF}=S u$, $y=Wd-Ku$ |
| Whitened pixels (dual) | $(I+K K^T)y=Wd$ | $u=K^T y$, $X_{\rm WF}=S u$ |

In both cases $\bar X=B^T P^T W y$. The identity terms keep the systems positive definite even for masked
pixels or zero unlensed B power. The preconditioner changes how quickly a solve converges. At finite tolerance
the two systems can give different errors in $\bar X$ and hence in the gradient.

## Choice of method

`MAPLensing` selects the solver and preconditioner with `cg_method="auto", prec="auto"`. Use `mp.describe()` to
inspect the choice. A standalone `WienerFilter.solve(method=None)` uses `"whitened"`, except for nonsingular
isotropic noise with `Clen`, where it uses `"data"`. Filters owned by `MAPLensing` inherit its choice.

For isotropic noise the data are already in harmonic space. If the largest lensed C/N at the last observed
multipole of T or E exceeds 30, solve for $\bar X$ directly with the delensing preconditioner (`"delens"`) if
polarization is used, or with the isotropic inverse lensed covariance (`"data"`) for T alone. Otherwise use
`"whitened"`. A singular combination of measured fields requires `"whitened"` even at high C/N.

For pixel noise the selection uses the lensed T and E spectra and the beam. Let `cut` denote the largest C/N
at the last measured multipole of each field, and `peak` the largest over all measured multipoles. Both use a
typical peak inverse noise density (99th percentile of positive weights, maximum for fewer than 100 pixels,
larger eigenvalue for polarization). The following rules apply in order within each group.

| Pixel data | Condition | Method |
|---|---|---|
| T or TEB | `cut <= 15` and `peak <= 1e4` | `"data"` |
| T or TEB | otherwise | `"dual_fcg"` |
| Flat EB | smaller eigenvalue everywhere at least 1% of typical peak | `"whitened"` |
| Flat EB | one strip direction with no large gaps and either `cut > 15` or `peak > 1e5` | `"dual_fcg"` |
| Curved EB | HEALPix above `2 nside`, equal data and unlensed bands | `"whitened"` |
| Curved EB | non-uniform, HEALPix at or below `2 nside` or another grid, and either `cut > 15` or `peak > 1e4` | `"dual_fcg"` |
| Remaining EB | `cut <= 15` | `"data"` |
| Remaining EB | otherwise | `"delens"` |

Small patches using `prec="cap"` and explicit `prec="ring"` or `"tiles"` on non-uniform curved maps select
`"dual_fcg"` before these rules. Uniform depth counts as uniform only on an exact quadrature. For deep T or
TEB on HEALPix use at least `lmax_dat / 2` for `nside`. The solver warns above `2.5 nside`.

Pixel `"data"` uses a static Woodbury preconditioner at peak depth. It includes a low-multipole block when
enabled and large enough, except on flat EB. At nonzero deflection `"delens"` includes a Jacobian-weighted
remap with a correction for loss of orthogonality on the discrete grid. The correction costs a second pair
of remappings. With the same quadrature bound as the static preconditioner, it keeps the preconditioner
positive even when the remap amplifies some modes. On HEALPix and general ring grids the code estimates
the bound numerically. See [Sec. 3.2 of the masked filter notes](../dev/masked_filter_notes.md).

## Stopping and fallbacks

`info["converged"]` compares the last entry of `info["residuals"]` to `tol` (`cg_tol` in `MAPLensing`).
For residual $r=b-Ax$ and preconditioner $M$, the relative energy residual is
$\sqrt{r^T M r/(b^T M b)}$. It measures the relative error in the $A$ norm exactly when $M=A^{-1}$.

- Harmonic CG normally tests $\|M r\|/\|M b\|$. The whitened solve also tests the energy residual and
  $0.2\|r\|/\|u\|$ (with a roundoff allowance) for pixel noise with temperature or curved blocks or tiles,
  and when the preconditioner extends the noise beyond the data cut at nonzero deflection. The last test
  helps detect errors hidden by very small preconditioner weights. These three tests also apply to the
  harmonic `"dual_fcg"` solves at zero deflection.
- Pixel CG and flexible CG test the energy residual. With an inner CG solve for $M$ this is a diagnostic
  based on the current application of $M$. The perturbation solver below recomputes its harmonic residual
  relative to the size of the zero-deflection solution.
- At zero deflection, harmonic `"dual_fcg"` allows up to six times `cg_maxiter` (extra allowance capped at
  1000 total). Without blocks, dual `"dual_fcg"` and the flat pixel dual methods allow up to 15 times
  `cg_maxiter` (cap 1500). These allowances never reduce the requested limit.
- At nonzero deflection, pixel `"delens"` can switch to the static preconditioner on breakdown. If either
  `"data"` or `"delens"` misses the tolerance, flexible CG with inner static solves can use up to
  `cg_maxiter` more steps. A switch starts a new residual history with the new preconditioner, appended to
  the previous one. `MAPLensing` warns about unconverged solves.

Compare timings at a fixed gradient error, since equal `cg_tol` can give different accuracies. For a survey mask of 40% of the sky with
uneven depth, the time to an error of 0.16% in the gradient at `lmax=1000` (`TEB`, S/N per mode of 0.3 and 8 at `lmax`)
is 1.6 times longer with `"data"` than with `"whitened"` at `phi = 0`, but 1.4 times shorter for the first at a lensed `phi`,
where most of the time of `run()` goes. For deep `EB` at `lmax=400`, `"dual_fcg"` takes 1.7 times longer than
`"whitened"` at `phi = 0`, and is 2.5 times faster at a lensed `phi`. For small problems with many mean-field simulations `"whitened"` can be faster overall, and is worth trying.

`prec="iso"` can stall for sharp masks at high S/N. With `"dual_fcg"` it disables the blocks and uses
flexible CG with inner static solves at nonzero deflection.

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
for high-S/N `T`/`TEB`), and 2-6 separate roughly circular patches use a block-Jacobi preconditioner. For non-disjoint
block or tile solves with full-rank reference covariance and zero beam below multipole 2, at lensed `phi`, `"dual_fcg"`
solves for the perturbation about the `phi = 0` solution by restarted flexible GMRES, with the `phi = 0` solution cached
per data map (seeded by `qe_start`). Deep polarization data can trigger a delensing correction to the
preconditioner. With singular reference covariance or a failed reference solve it uses flexible CG with an
inner harmonic solve. At `phi = 0`,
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
lensed `phi` the same conditions and fallback as on the sphere apply to perturbation FGMRES. On a 15-degree box (n = 256, 4' beam,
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
take 66 iterations (8 s) and 20 outer iterations (40 s). At high S/N, disabling these blocks
with `prec="iso"` can prevent convergence. Deep EB on a patch bounded along both axes uses `"delens"` when
`cut > 15`. For a simple binary mask, try `cg_method="data"` to avoid the remappings in the
preconditioner. Compare the filtered maps at tighter tolerance and time a whole MAP run. With varying
depth and warm starts, `"delens"` can still be faster. For a mask with many holes, also try `"dual_fcg"`.
At `phi = 0`, `"dual_fcg"` with strips or tiles batches the mean-field simulations as on the sphere.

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
