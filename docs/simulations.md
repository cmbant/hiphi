# Estimators on maps and simulations

## The full sky

`maps.qe_alm(rec, tlm, elm, blm)` evaluates the (unnormalized) estimator on harmonic coefficients in the ducc0/healpy
layout: the unfiltered fields, with the beam and pixel window divided out, in the units of the spectra. Fields the
estimator does not use may be `None`. `rec.normalize(xbar)` normalizes it.

```python
from hiphi import maps
grid = maps.GLGrid(2 * rec.lmax + rec.Lmax, rec.Lmax, thin=True)     # reuse the geometry over simulations
k = rec.normalize(maps.qe_alm(rec, *maps.gaussian_alm(rec.Ctot, rng=1), grid=grid), "kappa")
ratio = maps.alm_power(k)[1:] / rec.N0()[1:]             # one Gaussian simulation: 1 within the noise (from L = 1)
```

`fields2=(tlm2, elm2, blm2)` gives the symmetrized estimator of two skies. A list of estimators (e.g. gradient and curl)
shares the transforms. For small patches a [cap around the pole](iterative.md#small-patches) replaces the full sky at a
fraction of the cost.

## A periodic flat box

`flatsky` has the same functions on a periodic box: `qe_flat`, `gaussian_teb`, `annular_power`, `annular_average`,
`normalize_flat`, `mc_rdn0_flat`, `mc_n1_flat`, `split_power_flat` and `mean_field_flat`. `teb_from_maps` makes their
Fourier coefficients from maps of T, Q and U (in the convention of HEALPix, as `FlatPixelNoise`), `maps_from_teb` does
the inverse, and `lgrid` has the wavevectors. Pass a `FlatGrid` to `qe_flat` to reuse the product grid and weights over
an ensemble. The lattice must reach the lmax of the estimator. `normalize_flat` uses the spherical response by default,
and `response="flat"` (`flat_response()`) the flat-sky response, which differs at L of a few; for a unit response at the
per-mille level give a calibration from simulations, `response(rec, n, box, shift)`.

## Realization-dependent N0

`rec.RDN0(cl_data)` is the semi-analytic realization-dependent N0, `N0[Chat, C] + N0[C, Chat] - N0[C, C]`, from the
measured total spectra `Chat` of the data maps (a dict with the spectra that the estimator uses from `TT`, `EE`, `BB`,
`TE` and optionally `TB`, `EB`, e.g. from `maps.alm_power`; also `ET`, `BT`, `BE` where two different maps make them
different). It removes N0 to first order in the difference between the data and model spectra. `cl_model` replaces
`rec.Ctot`. `rec.cross(other).RDN0` and `FlatSkyBiases.RDN0u` work in the same way.

`maps.mc_rdn0(rec, d, [(S1, S2), ...])` is the Monte Carlo version, `4 <|x[d, S]|^2> - 2 <|x[S, S']|^2>`, with its
error, also for cross-spectra (`cache=False` uses less memory and is slower).

For a noise variance that varies over the observed area, `v(n) N_l`, while the filter does not, the N0 of masked maps is
the mean over the sky of that of the local depth, weighted by the fourth power of the mask. N0 is quadratic in the
spectra, so it needs only the first two moments of the depth, which `maps.depth_moments` gives:

```python
depth = maps.depth_moments(1 / hits, mask)                 # hits where the mask is not 0
rec.N0(depth=depth), rec.RDN0(cl_data, depth=depth)        # cl_data and the noise of rec: measured spectra / mean(mask**2)
```

The noise of the model must be that of the masked maps, `<mask^2 v> N_l / <mask^2>`. The usual formula is too low by a few
per cent for the depth of a typical ground-based survey, which matters where N0 is much larger than the signal
([a test](validation.md#simulations-of-the-biases)). It is for data that are filtered with one isotropic filter; the
gradients of the mask and of the depth are neglected, and RDN0 takes `Chat - C` to be a difference in the noise.

For bispectra `maps.rd_bispectrum` does the corresponding [subtraction](bispectra.md).

## Data splits

`maps.split_power(rec, [d1, d2, ...])` is the power spectrum from at least 4 splits of the data with independent noise,
using only products of four different splits (Madhavacheril et al. 2021), which has no bias from the noise, whatever its
spectrum. The Gaussian bias left is that of the sky, `rec.cross(rec, noise_cross=0).N0()`, with the
realization-dependent `RDN0` of the same object (for the mean cross-spectra of the splits) or `maps.mc_rdn0(rec, splits,
sims, splits=True)`.

`maps.mean_field(rec, sims)` returns the Monte Carlo mean field of the normalized estimates in two halves, one for each
side of a power spectrum (`splits=True` for simulations of the splits), and `split_power(..., mean_field=(mf1, mf2))`
subtracts them. `split_power` also takes a list of reconstructions (e.g. gradient and curl), which share the transforms,
and `return_estimate=True` gives the mean of the estimates from two different splits with the power: the average of these
over the simulations is their mean field, without a second pass (for each simulation, leave its own out).

`MAPLensing.simulate(rng, splits=m)` makes `m` splits of a sky for [pixel noise](iterative.md#masks-and-anisotropic-noise),
each with `m` times the noise variance.

## Monte Carlo N1

`maps.mc_n1(rec, same, diff)` is `2 <|x[S_phi, S'_phi]|^2> - 2 <|x[S, S']|^2>`, from pairs of simulations with
independent CMB and noise that share the lenses (`same`) or do not (`diff`). With `X_ak = lens(u_k, phi_a) + n_k`, `same
= [(X11, X12), (X21, X22)]`, `diff = [(X11, X22), (X21, X12)]` and `group=2` the Gaussian part of the power cancels
within each group. `MAPLensing.simulate(rng, phi=phi)` makes such skies.

It contains all orders in the lenses, so at second order also the pair bias `rec.N2` (but not `rec.N2_M`, since the two
skies do not share the CMB). The lenses must reach `2 lmax`, the modes that source N1, or the comparison is with
`rec.N1(clpp=...)` for the simulated lensing power. For polarization the unlensed CMB should reach well beyond `lmax`.

## Masks and uneven depth

`hiphi.iterative.QuadraticLensing` makes the quadratic estimates of masked maps with uneven noise, and their debiased power
spectra, as for the [Planck PR4 lensing](https://arxiv.org/abs/2206.07773). It takes the noise model and the filter of a `MAPLensing` solver
([masks and noise](iterative.md#masks-and-anisotropic-noise)), on the full sky, a small patch or a flat box:

```python
from hiphi.iterative import MAPLensing, QuadraticLensing

mp = MAPLensing(spec=spec, Lmax=2000, noise=noise)          # the sky, bands, mask, depth and beams
qe = QuadraticLensing(mp)                                   # filter="kappa" (the default) or "cmb"

x = qe.filter(t=T, q=Q, u=U)                                # the data, filtered with the inverse of their covariance
sims = np.lib.format.open_memmap("filtered.npy", "w+", x.dtype, (200, *x.shape))         # or a list, if they fit in memory
phis = []                                                   # the lenses, to Lmax
for i in range(len(sims)):
    maps_i, phi_i = mp.simulate(i, lmax_sim=lmax + 1000, Lmax_sim=lmax + 1000)
    sims[i] = qe.filter(*maps_i)
    phis.append(phi_i)

d = qe.patches.likelihood_data(edges)                       # windows, N1, model and Gaussian covariance: docs/biases.md
bands = qe.bandpowers(x, sims, d)                           # less the mean field, RDN0 and N1
cov = qe.simulated_cov(sims, d, n_data=len(sims))           # the simulations treated as the data, with their own mean field and RDN0
A = cov.mean / d.bin(d.clkk)                                # what the normalization neglects
data, C = bands / A, cov.cov / np.outer(A, A)               # for the model d.theory()
R, err = qe.mc_response(sims, phis, d)                      # A is about R ** 2: a check, or for bands that are noise
```

- `qe.patches`, a [`PatchReconstruction`](biases.md#masks-and-uneven-depth), normalizes the spectra. It neglects the edges of the
  mask. The correction for them is `A`, the mean of the debiased bands of the simulations over the C^kappakappa of their lenses (the "Monte Carlo
  correction" of Planck): in [tests](validation.md#quadratic-estimates-from-masked-maps) a few per cent below 1, and more for the lowest bands of small
  patches. From n simulations its error adds a fraction 1 / n to the variance of a band. `mc_response` is the mean response from the cross-spectra with the lenses of the
  simulations, which has a smaller error where the noise dominates. Its square leaves out the variation of the response over the area and the coupling of modes by the mask.
  The correction for the cross-spectrum with another tracer is from `cross_power` with the lenses.
- `likelihood_data` takes 0.5 (T), 1.5 (EB) or 2.5 minutes (TEB) on four cores at lmax 3500-4000 for each depth in `qe.patches.nodes`, at most `n1_nodes` = 3, or more
  if the ratio of the depths of T and P varies or some areas have only one of them. `QuadraticLensing(mp, n1_nodes=1)` is faster. Save `d` with `pickle`.
- `estimate`, `mean_field` (from two halves of the simulations, one for each side of a spectrum, so that their noise adds no bias),
  `power`, `cross_power` and `rdn0` are the parts of `bandpowers`, also for bands given by their edges. As in all lensing reconstructions L = 1, which is dominated by
  the motion of the Earth, and the lowest few L, by the mean field, should not be used.
- On the sphere `Lmax` can be larger than the `lmax` of the data. Where their pixels do not resolve products of fields to `Lmax` (beyond 2.44
  nside for HEALPix and B / 2 for a Gauss-Legendre grid of band B), the kappa-filter interpolates the noise linearly to a finer grid. This needs maps on rings: a `PatchPixelNoise` made from a
  list of points uses its own pixels, with a warning if they are too large. The sharp edge of a mask is smoothed by the size of a pixel, so apodize it.
  For most of the sky the finer grid is large: 75 million pixels for nside 1536 and `Lmax` 5000, with 1.8 GB for its three maps (one for `"cmb"`, only if `mc_response`
  is used) and a peak of about 5 GB. These are 2.5 times larger if some of the rings with data are isolated or in narrow strips.
- The kappa-filter gives less weight to noisy areas only where the noise dominates, so it uses more of the sky at low L. For
  wavelengths of more than about a third of the width of the patch it can be worse than `"cmb"`, as it gives more weight to the edges.
- `simulated_cov` needs an RDN0 for each simulation. As for PR4 it takes only `n_rd` (16) others for each, and divides the variance by the known
  excess from their number, so it costs `1 + n_rd / 2` estimates per simulation and no more
  filtering. The RDN0 of the data also has noise: from n simulations, 6 / n times the variance of N0 alone, which `n_data` adds. `qe.mc_n1` has the N1 from pairs of simulations with the same lenses.
- A filtered sky (T, E, B) has 0.3 GB at lmax 5000 on the sphere, and only two of them are read at a time. `simulated_cov` keeps the modes of one map of the lenses for each simulation in memory.
- The simulations need the lenses and the unlensed CMB well beyond lmax, since they make some of the lensed power below it: without, the
  N0 of EB at 5 muK-arcmin is 5% too low.
- For T from the ground use the real noise spectrum, in the beam of the noise model: with white noise at all l, the filter of T and
  polarization can take minutes instead of seconds for each map.
