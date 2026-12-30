# Iterative (MAP) reconstruction from maps

`hiphi.iterative.MAPLensing` finds the maximum a posteriori lensing potential of T, E, B data on the full sky (packed
`alm`, the default) or a periodic flat box (`sky="flat"`, n x n Fourier grids in the conventions of `flatsky.maps`), as
in Hirata & Seljak (2003) and Carron & Lewis (2017). It starts from the Wiener-filtered quadratic estimate (`init="qe"`;
or `"newton"`, `"zero"`) and minimizes with L-BFGS.

```python
import numpy as np, hiphi
from hiphi.iterative import MAPLensing

exp = hiphi.Experiment(delta_T=1.0, fwhm=1.0, lmin=30, lmax_T=3000, lmax_P=3000)
mp = MAPLensing(exp, "TEB", sky="flat", n=512, box=np.radians(15.0))  # lmax_unl = lmax + 500, Lmax = lmax
(t, e, b), phi_in = mp.simulate(rng=1)    # lensed CMB + noise for this solver

res = mp.run(t, e, b, n_iter=8)           # phi[0]=0, phi[1]=QE start, phi[2:]=L-BFGS; res.info: J, gnorm, cg
kappa_hat = res.normalized()              # kappa with approximately unit response (mp.expected_response())
b_tmpl = res.b_template()                 # lensing B-mode template
it = mp.forecast(n_iter=6)                # model for this solver: IterativeLensing with Lmax_delens = mp.Lmax
L, rho = mp.correlation(res.phi[-1], phi_in, edges=np.arange(100, 3001, 100))   # rho^2 ~ C^pp / (C^pp + N0 + N1) of it
```

This run takes 16 s on four cores (7 s for `"EB"`).

## What it assumes

The estimate is the maximum of the posterior for Gaussian unlensed CMB, noise and lenses, and so depends on their
assumed spectra: the unlensed spectra and `C^phiphi` of `spec` (default: the fiducial model) and the noise model
(isotropic with any `N_l`, or uncorrelated between pixels with any depth and mask). The solver uses the unlensed spectra
only, as the lensing is explicit in its operator. The lensed gradient spectra enter in the quadratic estimate it starts
from, and in the model (`mp.forecast()`), which uses at each step those lensed by the residual lenses.

A wrong `C^phiphi` or noise level mostly rescales `phi`, by as much as the Wiener filter that `res.normalized()` divides
by. With `C^phiphi` 10% too high the MAP lenses are 0.2-2% larger at L < 1000 and 5-7% at L = 1000-2000 for EB at 1
muK-arcmin, and up to 9% for TEB at 5 muK-arcmin. The filter for the same assumptions follows this to better than 1% at L >
300, and the correlation with the true lenses changes by less than 0.001 (0.006 for half the true `C^phiphi`). A 10%
error of the noise power has similar effects. Unlensed spectra 2% too high change `phi` by 0.3% at most.

## Options

- **Range of multipoles.** `lmax_unl` must exceed the data band to model the power lensed into it (default lmax + 500;
  with `lmax_unl = lmax` the EB power at lmax 1000 is 1.4 times too large at L > 500). `Lmax` must reach the lenses that
  matter (default lmax; for lmax of 1000 or less take about 2000, since lenses left out bias the rest by 5% at L =
  200-400). On the flat sky the grid must reach `lmax_unl`.
- **Convergence.** `run()` iterates until the gradient is `grad_tol` (1e-3) of that at `phi = 0` (`res.converged`), at
  most `n_iter` (60) times: 3-10 for most data, 20-40 for polarization at 1 muK-arcmin and lmax 1000. `init=res`
  continues an earlier run, and `callback=f` calls `f(phi, info)` after each iteration (return `True` to stop). The
  Wiener filter has the tolerance `cg_tol`, looser in the first iterations (`cg_tol_adapt`).
- **Mean field.** For isotropic noise `mf="analytic"` (the default) is the average over lenses with the power of `phi`:
  exact near `phi = 0`, and for a MAP estimate its error moves the lenses by 0.03-0.06 of their posterior standard
  deviation per mode, less than the Monte Carlo noise of `mf="mc"` with 40 simulations. `mf="linear"` is the
  response at `phi = 0` alone, which is too large for deep polarization at low lmax, and `mf="none"` leaves it out. The
  estimate then has another response: for temperature at lmax 3000-4000 it is up to about 30% lower, and for deep
  polarization at low lmax tens of per cent higher. `mp.expected_response()` and `res.normalized()` include this to first
  order and warn where that is not enough. They do not model the response with `mf="linear"`, and `mp.map_wiener` is
  always for the default mean field: use simulations (`mp.empirical_response`, `mp.calibrate_debias`) for the others.
- **Simulations.** `mp.simulate(rng, phi=None, lmax_sim=None, Lmax_sim=None, Omega=None)` draws the unlensed CMB and the
  lenses, and adds the beam, pixels and noise of the noise model. `Omega` adds a curl potential. With `phi` given, calls
  with the same seed share the CMB and the noise.
- **Response.** `mp.expected_response()`, the default of `res.normalized()`, is the model for the sky that the solver
  assumes. For `EB` at `lmax=1000` and 1.4-4.2 muK-arcmin simulations agree with it to 6% for L < 700 and 10% up to L =
  1000, where it is up to 55% above `it.W`; use `mp.empirical_response` if that is not enough.
- `res.b_template()` is built from the B map used to reconstruct `phi`, so subtracting it from that map has the usual
  internal-delensing bias.
- `CurvedLensingOp` and `FlatLensingOp` used directly for simulations need `band=lmax_dat + lmax_unl + Lmax`: the
  remapped field is not band limited, and their default band gives lensed B modes wrong by tens of per cent.

## Masks and anisotropic noise

For pixel maps pass a noise model as `noise=`: `CurvedPixelNoise.healpix`, `CurvedPixelNoise.gl` or other `ducc0` ring
geometries, or `FlatPixelNoise`. It has inverse-variance maps (diagonal or 2x2 in Q and U) that are zero in masked
pixels, and beams per multipole. `run()` then takes the maps `t=T, q=Q, u=U`. For white noise of `depth` muK-arcmin the
weight is `mask * pixel_area / (depth * hiphi.spectra.ARCMIN)**2`, with the depth of Q and U (`sqrt(2)` times that of T for
the same detectors) for `ninv_P`.

The model of the sky has no monopole or dipole. Remove them from a masked T map outside the mask, with the same weights: an
offset or a residual dipole of 10 muK (`|b| > 20` degrees, 10 muK-arcmin) changes the filtered T by of order 100% at `l <
10`, and by several per cent up to `l` of about 100.

```python
import ducc0, numpy as np, hiphi
from hiphi.iterative import CurvedPixelNoise, MAPLensing, gaussian_beam

nside, lmax = 64, 128
hb = ducc0.healpix.Healpix_Base(nside, "RING")
th, ph = hb.pix2ang(np.arange(hb.npix())).T
mask = (np.abs(np.cos(th)) > np.sin(np.radians(20.0))).astype(float)      # |b| > 20 deg Galactic cut
aniso = 0.6 + 0.8 * (0.5 * (1.0 + np.sin(th) * np.cos(ph)))               # anisotropic scan depth
ninv_T = mask * aniso * (4.0 * np.pi / hb.npix()) / (10.0 * hiphi.spectra.ARCMIN) ** 2
noise = CurvedPixelNoise.healpix(nside, lmax, ninv_T=ninv_T, beam_T=gaussian_beam(30.0, lmax), fields="T")

mp = MAPLensing(spec=hiphi.spectra.camb_spectra(lmax + 100), Lmax=lmax, lmax_unl=lmax + 30, noise=noise)  # +30: T at low lmax
(T_obs, _, _), phi_in = mp.simulate(rng=1)
res = mp.run(t=T_obs, n_iter=6, mf_sims=12, mf_seed=7)
```

By default (`mf="hybrid"`) the mean field is a Monte Carlo one at `phi = 0` (`res.mf0`, `res.mf_qe`, which the solver
keeps for its next runs with the same `mf_sims`, `mf_seed` and tolerances, whatever the data) with the analytic response
at finite `phi` for the mean depth of the observed area. Its simulations
are filtered to a looser tolerance than the data (`mf_cg_tol`), which makes an error far below their Monte Carlo noise.
For temperature alone, `mf_method="std"` has two to six times less variance than the default at L < 30, for patches of
15-20 degrees, and more at L > 200. `mf="mc"`
evaluates a Monte Carlo mean field at every `phi`, with common random numbers. The analytic response is applied to the
lenses weighted by the depth (the square root of the inverse variance relative to its mean over the observed area):
without this, a negative response (low L of deep polarization) would let the lenses in an unobserved or shallow area
grow without limit. With polarization the depth is that of the polarization, so in an area with temperature data alone
the response is left out. The opposite case is less safe: do not combine deep temperature data with shallow polarization
over a much larger area, where the response of the temperature would be applied too. At the MAP lenses it agrees with
simulated mean fields to about 0.3% of the curvature (Fisher information plus prior) at every L, within their Monte
Carlo error, for 2 muK-arcmin polarization in a patch of 5 degrees radius. Five iterations are not converged there: the
amplitude of the lenses changes by several per cent more with the default number.

`res.mf_noise_fraction(edges)` is the power of the Monte Carlo noise of the mean field in the estimate relative to that of
the estimate, and `run()` warns if it is above 5% in a band at L >= 10. This noise is the same in all runs with the same mean field, so it
does not average down over simulations, and it can remove the gain of the iterations over the quadratic estimate
at low L: use more simulations (`mf_sims`), of which the noise power goes as the inverse.

`opts = mp.mean_fields("mf.npz", mf_sims=100)` computes the mean fields once, or reads them from the file if it exists,
and `mp.run(..., **opts)` uses them, e.g. in several processes. `res.save("map_1.npz")` writes a result, and
`mp.load_result("map_1.npz")` reads it for a solver with the same sky, bands, spectra and noise, which is checked. The arrays
are read when they are used, so `calibrate_debias` can take a list of many such results without holding them in memory.

**Noise that is not white.** The noise of the model is white in each pixel, with any variance. Isotropic noise of another
shape, e.g. 1/f noise at low `l`, goes into the beam: with noise `N_l` of the map (before the beam is divided out) and its white
level `N_w`, multiply the maps by `g_l = sqrt(N_w / N_l)` in harmonic space, and use `beam_T = g_l B_l` (`beam_P` with the
`N_l` of polarization) and the inverse variance of the white noise. The filtered maps then have white noise and the
effective beam. Modes at low `l` that are lost, or left out, need a very small `g_l` but not zero, in the filter and in the beam,
since the tile preconditioner of the Wiener filter, much the fastest for irregular masks, needs beams without zeros from `l = 2`. For noise with an amplitude that varies over the sky
this holds where it varies slowly on the scale of the filter `g_l`. Filter the maps before they are masked, or with a wider
apodized mask than that in the inverse variance, since the filter spreads the edges. For a filter that also depends on
direction (scan-synchronous modes, or large-scale modes lost along the scan) there is no such exact description.

The solver chooses the method and the preconditioner of the Wiener filter; `mp.describe()` says which, and how much
memory they take. See [Wiener filter](wiener_filter.md) for the choices, their limits and timings. Apodizing cuts that
are not along the pixel rings by 1-2 degrees avoids a slowdown from the staircase of HEALPix pixels, and with an S/N per
mode above about 2000 at `lmax`, raise `lmax` towards the beam scale.

## Other tracers of the lenses

Galaxies, the cosmic infrared background or a lensing reconstruction from other data can be combined with the CMB in the
same MAP estimate. The prior of the lenses is then that given the tracers: Gaussian, with their Wiener-filtered
combination as its mean and the power `C^phiphi (1 - rho^2)`, where `rho` is the correlation of that combination with
the lenses.

```python
kk = mp.spec["kk"][:3001]                                         # example: galaxies with C^kg = kk, C^gg = 1.5 kk + noise
gals = hiphi.LensingTracers(cl_cross=kk, cl_auto=1.5 * kk + 1e-8)
mpt = MAPLensing(exp, "EB", sky="flat", n=512, box=np.radians(15.0), tracers=gals)
data, phi_in = mpt.simulate(rng=1)
maps = mpt.simulate_tracers(phi_in, rng=1)                        # maps of the tracers, in the layout of phi
res = mpt.run(*data, tracer_maps=maps)
rho2 = mpt.forecast().rho2()                                      # model of the squared correlation with the lenses
```

- `LensingTracers` takes any number of tracers: `cl_cross` of shape (n, lmax + 1) with the convergence (`norm="phi"` for
  the potential), and `cl_auto` (n, n, lmax + 1) with the total auto- and cross-spectra between tracers (including noise
  and their shared lensing signal). `np.inf` in an auto-spectrum leaves those multipoles of the tracer out.
  `LensingTracers.from_noise(spec["pp"], N)` is a reconstruction from other data with noise `N`,
  `from_correlation(spec["pp"], rho)` is for forecasts, and `LensingTracers.combine(t1, t2, ..., clpp=spec["pp"])`
  combines tracer sets whose noises are mutually independent while keeping their original map units.
- `res.normalized()` and `res.b_template()` work as without tracers. The normalization is that of the average over the
  scatter of the tracers about the lenses.
- The noise of the tracers has to be independent of the CMB maps: foregrounds that are in both (the CIB in the
  temperature, for example) are not modelled. The tracers have to cover the area of the CMB data, and their maps are
  taken to be isotropic, without a mask (on a rotated patch with `PatchPixelNoise` / `cap=True`, pass tracer maps
  rotated into the patch frame with `patch.to_patch`).
- `hiphi.IterativeLensing(exp, fields, tracers=gals)` is the forecast. Its `N0()` and `N1()` are those of the CMB part, on
  the CMB delensed with both.
- Do not cross-correlate the combined estimate with the same tracers, or with others that share their noise: their noise
  is in the estimate.
- `simulate_tracers` and `simulate` can take the same seed. For masked data, outside the mask the estimate is that of
  the tracers alone.
- The debiasing of the power spectrum is for reconstructions from the CMB alone, since the spectrum of the combined
  estimate depends on the assumed cross-spectra.

## Small patches

For data on a patch that fits in a circle, turn the centre of the patch to the north pole and use only the rings and the
orders `m <~ l sin(theta)` that reach it. This makes no flat-sky approximation.

```python
patch = CurvedPixelNoise.healpix(nside, lmax, ninv_P=ninv, beam_P=beam, fields="EB").at_pole()
mp = MAPLensing(noise=patch, spec=spec, cap=True)
phi = patch.to_sky(mp.run(q=q, u=u).phi[-1])                              # q, u: the original full maps
```

The maps are not rotated or interpolated: the pixels stay as they are, at arbitrary points of the cap. `PatchPixelNoise`
can also be given the positions of the pixels of any other map projection. Coefficients are in the rotated frame, and
`patch.to_sky` and `patch.to_patch` convert them. The sky is lensed in the cap and left unlensed outside; the margin
around the patch follows from `lmax` and the beam (`cap=radius` in radians sets it).

For quadratic estimators `maps.CapGrid` replaces `GLGrid`:

```python
alm = [maps.rotate_alm(a, lon, lat) for a in (tlm, elm, blm)]      # of the masked maps; lon, lat (radians) of the centre
grid = maps.CapGrid(2 * rec.lmax + rec.Lmax, np.radians(10 + 4), rec.Lmax)      # patch radius 10 degrees and a margin
xbar = maps.qe_alm(rec, *alm, grid=grid)
```

For a patch of 10 degrees radius on two threads:

| step | `lmax` | full sky | cap | gain |
|---|---|---|---|---|
| GMV quadratic estimator | 1000 | 1.18 s | 0.22 s | 5 |
| | 3000 | 17.8 s | 2.0 s | 9 |
| lensing T, E, B | 3000 | 12.4 s | 0.55 s | 23 |
| its transpose | 3000 | 12.1 s | 0.61 s | 20 |

The transforms use the method of [Carron & Reinecke (2026)](https://arxiv.org/abs/2603.17166), which should be cited if
you use them, with the authors' C++ code [capsht](https://github.com/carronj/capsht) where that is installed (`git clone
--recursive`, then `pip install`; about 1.5 times faster), and otherwise with the transforms of ducc0.

## Debiasing the power spectrum

In these examples `mp` is that of the first example, without a mask, and the data have the full lensing power of a real sky:

```python
full = dict(lmax_sim=mp.lmax + 1500, Lmax_sim=2 * mp.lmax)
(t, e, b), phi_in = mp.simulate(rng=1, **full)
res = mp.run(t, e, b, n_iter=8)
```

**With simulations (recommended).** The noise bias of the MAP spectrum is calibrated on MAP reconstructions of
simulations:

```python
edges = np.array([60.0, 120.0, 200.0, 300.0, 450.0, 650.0, 900.0, 1200.0])
sims = [mp.simulate(rng=i, **full) for i in range(100, 140)]    # (data, phi_in)
cal = mp.calibrate_debias([mp.run(*d, n_iter=8) for d, _ in sims], [p for _, p in sims], it=mp.forecast(), edges=edges)
cl_kk_hat = cal.debiased_spectrum(res)                 # calibrated total noise and realization-dependent correction
```

- For isotropic noise the calibration has a normalization and a fitted transfer per band. For masks or varying depth
  give pairs of reconstructions that share `phi_in` (`phis_hat_b=`); the band-power response then replaces a scalar
  `fsky`, and `mode="paired"` measures the noise from their difference.
- The noise `cal.N_mc` includes N1 and the Monte Carlo noise of the mean field: do not subtract them again. Run the
  simulations with the `mf` mode, `n_iter` and tolerances of the data, and with other seeds than those of any simulated data
  that it is applied to.
- With `mode="paired"` on a mask there is also `cal.mean_power`, the power of the common mean of the estimates, which is not in
  `N_mc` or `cal.rdn0(res)`. `cal.debiased_spectrum(res)` subtracts everything, so prefer it to combining the parts.
- Bands must not include modes where the reference filter vanishes together with others.
- `cal.rdn0(res)` is that total noise with a realization-dependent shift from the delensed fields of the data, at no extra
  cost, and its error. The shift alone is `cal.delta_rdn0(res)`, with zero mean over the calibration simulations.
- `mp.run(..., keep_steps=False)` keeps only the last estimate of each run, to save memory.
- `cal.calibration_covariance(res)` and `cal.calibration_error(res)` are the uncertainty from the finite number of
  simulations.
- The simulations need the full lensing power of the sky. `mp.simulate` stops the lenses at `mp.Lmax` and the unlensed
  CMB at `mp.lmax_unl` unless told otherwise as above, which makes N0 about 6% too low for EB at 3 muK-arcmin with lmax
  = Lmax = 1000. Simulated data that the calibration is applied to need the same bands.

**Without MAP simulations.** For isotropic noise the model of
[IterativeLensing](biases.md#model-of-iterative-reconstruction) gives the response, N0 and N1:

```python
from hiphi.iterative import bin_spectrum
it = mp.forecast()
rdn0, _ = res.rdn0(data=(t, e, b), it=it, edges=edges)
n1 = bin_spectrum(mp, it.N1(flat=True), edges)
cl_kk = res.debiased_spectrum(mp.map_wiener(it=it), rdn0=rdn0, n1=n1, edges=edges)
```

This is adequate for noise of 5 muK-arcmin or more, or in bands dominated by the signal. For deep polarization, low lmax
or varying depth use the calibration.

**Mean-field noise.** `res.mf_noise_bias()` is a linear estimate of the bias from the Monte Carlo noise of the mean
field, and `res.split_half_mf(data)` runs two MAP solves with independent halves of it.

**Curl.** `res.delensed_curl()` is a curl null test at no extra cost, from the gradient with respect to the curl
potential. `MAPLensing(..., curl=True, cloo=...)` reconstructs phi and the curl potential jointly (`res.Omega`,
`res.normalized(W_curl, field="curl")`), with the [sign convention](bispectra.md#bispectrum-of-the-field-rotation) of
healpy and lenspyx.
