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
