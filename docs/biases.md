# Response and power spectrum biases

`Reconstruction` has the estimator, its true response and its biases for a survey. The biases are in the convergence
normalization (`norm="kappa"`, the default; `"phi"` or `"deflection"`), as arrays from L = 0, or at the multipoles `Ls`
you give.

| call | bias |
|---|---|
| `rec.response(field)` | response to the lenses, or to another field |
| `rec.N0()`, `rec.RDN0(cl_data)` | Gaussian bias, and its [realization-dependent version](simulations.md#realization-dependent-n0) |
| `rec.N1()` | first order in C^phiphi, all L; `matrix=True` also returns dN1_L / dC^phiphi_L' |
| `rec.N2(Ls)` | second-order pair bias: a ring of two second-order links with their lenses contracted |
| `rec.N2_M(Ls)` | power spectrum of the second-order mean of the estimator |
| `rec.N32(Ls, B)` | first order in the bispectrum of the lenses |

`rec.cross(other)` has the same methods for the cross-spectrum of two estimators.

## Survey and estimator

`Experiment(delta_T, fwhm, lmin=2, lmax_T=3000, lmax_P=3000, pol_factor=sqrt(2), lmin_P=None, N_T=None, N_P=None)`:
white noise of depth `delta_T` (muK-arcmin; `pol_factor * delta_T` for polarization) deconvolved by a Gaussian beam of
`fwhm` arcmin, or noise spectra `N_T`, `N_P` (arrays from l = 0, beam-deconvolved, e.g. with 1/f noise or residual
foregrounds). Temperature uses `lmin` to `lmax_T` and polarization `lmin_P` (default `lmin`) to `lmax_P`.

`Reconstruction(exp, fields="TEB", curl=False, spec=None, Lmax=None, ...)`: `fields` is `"T"`, `"EB"` or `"TEB"`, and
`Lmax`, the largest reconstruction multipole, is 2 lmax by default. The weights of lensing estimators use the lensed
gradient spectra (`weights="unl"` or `"len"`: unlensed or lensed). The response includes the perpendicular gradient
spectra (`perp=False` leaves them out), so the estimator is normalized by its actual response rather than by 1/N0;
`perp_weights=True` also puts them in the weights, and then N0 = 1/R again (for phi, with the joint filter). For other fields, pairs and weights see
[estimators](estimators.md).

## Your own spectra

Without `spec` the spectra come from CAMB, and are cached in `$HIPHI_CACHE` (default `~/.cache/hiphi`). The default
model is H0 = 67.5, ombh2 = 0.022, omch2 = 0.122, mnu = 0.06 eV, tau = 0.055, As = 2.1e-9, ns = 0.965 with non-linear
lensing; keywords (`H0=70`, ...) or `camb_pars` change it.

`spec` is a dict of raw C_l from l = 0 (not D_l), in the units of the noise (muK^2):

| keys | spectra |
|---|---|
| `len_TT`, `len_EE`, `len_BB`, `len_TE` | lensed CMB without noise (the noise of `Experiment` is added) |
| `grad_TT`, `grad_EE`, `grad_BB`, `grad_TE` | lensed gradient spectra for the response (unlensed spectra give the leading-order one) |
| `perp_EB`, `perp_TB` | optional: perpendicular gradient spectra (sign convention in the docstring of `spectra`) |
| `unl_*` | for `weights="unl"` |
| `pp` | raw C^phiphi_L, for N1 and N2 |
| `gradgrad` | CAMB's gradient-gradient spectra, for the exact N2 |

The biases are convolutions of the spectra, and spectra that stop too early raise an error rather than being truncated
silently. N1 needs C^phiphi to 2 lmax (`Lpmax` truncates deliberately). N2 needs C^phiphi to its largest lens mode
`qmax` (default lmax + 2000) and the response spectra to lmax + 2000. `Reconstruction` computes the CAMB spectra to
max(Lmax, 2 lmax, lmax + 2500). They have scalar perturbations alone, so no primordial B modes.

## N1

The full-sky N1 at all L costs about as much as a flat-sky calculation: the two estimator points are integrated over
their separation and the lens position over the sphere (truncated where that is harmless), with exact rows from
one-dimensional Wigner transforms at low L. `rec.N1(flat=True)` is the flat-sky calculation, with the same output and
about twice as fast. Its L <= 30 come from the exact full-sky rows, as the flat-sky N1 at L = 2 is 24% (T) to 48% (EB)
high without the normalization, and 19-39% low with that of the flat-sky response (1-2% at L = 10). `clpp=` is another
lensing spectrum in the trispectrum.

`rec.bispectrum().N1(Ls, cl, field)` is the flat-sky N1 from the power of any field, e.g. the bias of a lensing or curl
power spectrum by field rotation (`"curl"`, with `cl` the spectrum of the curl potential) or birefringence (`"rot"`). For
post-Born lensing the first is `4 C^omegaomega / [L(L+1)]^2` with C^omegaomega from
`camb.postborn.get_field_rotation_power`; see [bispectra.md](bispectra.md#bispectrum-of-the-field-rotation) for the
conventions and the bispectrum of the rotation with two convergences.

## N2

N2 is calculated on the flat sky, at a few seconds per multipole. It uses the exact second-order lensing response (the
lens-averaged second-derivative tensor of the CMB correlations) when the spectra have `gradgrad`, as those of
`camb_spectra` do; N^(3/2) and the bispectrum of reconstructions use it too. `f2="grad"` uses the lensed gradient spectra
instead, which for 40 <= L <= 1000 changes the pair term `rec.N2` by up to 2.5% and the mean term `rec.N2_M` by 1-7% for
temperature, GMV and low-noise polarization (up to 13% for polarization at higher noise, where it is negligible), and N^(3/2)
by about 5%. The default
accuracy is about 2e-4 at lmax 2000 and 2e-3 at lmax 3000 (`qmax=lmax + 3000, nq=(64, 16)`: 2e-4 there).

## Lens bispectrum: N^(3/2)

`rec.N32(Ls, B)` is the bias from large-scale structure and post-Born lensing, on the flat sky with the non-perturbative
responses. `B(L1, L2, L3)` is a function of arrays of multipoles: the bispectrum of the convergence, or of phi or the
deflection (`bnorm=`).

```python
B = hiphi.LensBispectrum()                                        # non-linear structure and post-Born lensing, from CAMB
N32 = rec.N32([100, 300, 1000], B)
lss = rec.N32([100, 300, 1000], B.select("lss", "tree"))   # from one of the parts
```

The structure uses the non-linear spectrum with the fitted kernel of Gil-Marin et al. (`fit="GM"`) or Scoccimarro &
Couchman (`fit="SC"`), or the tree-level kernel (`fit="tree"`; `fit="linear"`: also with linear spectra). The post-Born
part is that of Pratten & Lewis (2016), in its full-sky form with L(L + 1) in place of L^2, and partly cancels it.
`B.lss(...)`, `B.postborn(...)` and `B.terms(...)` give the parts of the bispectrum.

`N32` interpolates a `LensBispectrum` from a table, which is made at the first call (about 2 s) and kept.
`tabulate=True` makes one for your own slow function, which must then be defined to twice the largest lens mode, 2 (lmax
+ 2000) by default; for several calls, pass `hiphi.TabulatedBispectrum(B, rec.lmax + 2001)` instead. `parts=True`
returns separately the mean term (one estimator at first and one at second order in the lenses) and the pair term (a
ring of a first- and a second-order link). RDN0 removes neither. `rec.N32_cross(Ls, B)` is the bias of the
cross-spectrum with an external field a, such as galaxies, with `B` the bispectrum of two lens modes and a (`L3`), which
is not symmetric in all its arguments and cannot be tabulated. For lmax 3000 and 12 multipoles N32 takes about 10 s for
T and 50 s for GMV on two threads.

## Dependence on the spectra

- `dlnR, dN1 = hiphi.cmb_derivatives(rec)` holds the estimator, filter and normalization fixed. Each dictionary has
  arrays indexed by reconstruction multipole L and CMB multipole l, starting at zero. They differentiate ln |R|^2
  (ln of the response product for a cross-spectrum) and normalized N1 in `D_l = l(l+1) C_l / (2 pi)`. For lensing,
  these are **gradient** spectra, with the perpendicular spectra held fixed. The TB estimator also needs TE because
  deflection converts E to B. `edges=` sums columns for changes constant in D within each half-open band.
- The response derivative is a full-sky integral. `rec.full.response_matrix("TE")`, for example, returns the
  unnormalized derivative of R in **raw** TE, with shape (1, Lmax + 1, lmax + 1). Pass `windows=` to sum over L
  inside the integral. Use `n1=False` in `cmb_derivatives` to skip N1, which takes most of the time: at lmax
  2000 on four threads all the derivatives take 8 s for T and 60 s for GMV (about three N1), and 1 s and 12 s without.
- The CMB derivative of N1 uses a flat-sky grid even with `flat=False`. The latter selects the full-sky N1 for
  rescaling the rows, except near cancellations. Single columns can be noisy. Check convergence in grid spacing
  `dl` and interpolation step `step` for narrow features, low L, or a small cross-bias. See [validation](validation.md).
- `rec.N1(matrix=True)` differentiates N1 in raw C^phiphi at fixed gradient spectra, and `cmb_derivatives` is at
  fixed C^phiphi. Their contributions add, as in `LikelihoodData.theory`, for the total changes in C^phiphi and in the
  lensed CMB. In contrast, `hiphi.lensing_derivatives(rec, edges)` gives total derivatives of ln |R|^2 and N1
  in ln C^phiphi with the unlensed CMB fixed. It already includes both effects, so adding either would count it twice.
- `Reconstruction(exp, est=rec.est, spec=other)` uses the same estimator on a different sky. It normalizes by the
  **new** response. To compare with the original normalization, multiply its auto-spectrum including N1 by
  `abs(R_new / R_fid)**2` where the fiducial response is nonzero.

### Likelihood

For a lensing reconstruction or a cross-spectrum of two lensing reconstructions, use bands with
`edges[b] <= L < edges[b+1]`. All lensing spectra below are raw convergence spectra from L = 0.

```python
d = rec.likelihood_data([8, 40, 100, 200, 300, 450, 700, 1000], fsky=0.4)
data = d.bandpowers(cl_hat, N0=rdn0)              # subtract RDN0 and the fiducial N1
model = d.theory(clkk, cmb)                       # raw lensed C_l in muK^2, e.g. {"TT": ..., "EE": ..., "TE": ...}
chi2 = (data - model) @ np.linalg.solve(d.cov, data - model)
d.save_cmblikes("mydata/lensing", data)           # mydata/lensing.dataset for Cobaya CMBlikes
```

For a model covering all the lens modes, the prediction to first order around the fiducial model is

```python
delta_clkk = clkk[:len(d.clkk_n1)] - d.clkk_n1
model = d.bin(clkk) + d.dkk @ delta_clkk + d.cmb_correction(cmb)
```

- `d.dkk` is the sum of `d.dN1_dkk`, at fixed CMB spectra, and `d.dgrad_dkk` (below). It includes lens
  multipoles beyond the measured bands. Supply `clkk` to at least Lmax and preferably
  the length of `d.clkk_n1` (through twice the largest CMB multipole). Omitted higher modes stay fiducial, with a
  warning if they matter.
- `d.dcmb` combines the response derivative times **fiducial** C^kappakappa (`d.dprimary_dcmb`) and the N1
  derivative (`d.dN1_dcmb`). The correction contracts these matrices with changes in the **D_l** of the lensed TT, EE
  and TE. The estimator responds to the gradient spectra, so `d.dgrad_dkk` adds the change of the gradient less that of
  the lensed spectra with C^kappakappa, and all of the change of gradient BB (from CAMB's derivatives at fixed unlensed
  CMB). It is the same with measured or fiducial CMB spectra. These are partial derivatives, so the lensing of the CMB
  is not counted twice. The perpendicular spectra and the model dependence of N2 and N^(3/2) are left
  out.
- `d.theory` adds the largest terms of second order: the products of the changes of the response from the CMB with those of C^kappakappa and
  of N1 from the lenses, in each band. `order=1` leaves them out, which is the linear form above and that of the files for Cobaya. In the
  [tests](validation.md) at lmax 3500 its error is 0.7% for 5% more A_s, where the default has 0.1-0.2%, and below 0.1% for a
  change of (Omega_c h^2, H0).
- `likelihood_data` is for quadratic estimators, and raises an error for the steps of `IterativeLensing`, whose response, N0
  and N1 depend on C^phiphi through the residual lenses: see [Dependence on C^phiphi](#model-of-iterative-reconstruction) for
  the MAP estimate. It needs the unlensed spectra (`unl_TT`, `unl_EE`, `unl_TE`) and CAMB.
- RDN0 removes the first-order change in disconnected noise. The default `N0=None` subtracts fiducial N0, useful
  for forecasts. A fixed N0 subtraction on real data leaves an extra model dependence. Use `bias=` for additional
  fixed biases such as N2 and N^(3/2), interpolated to L = 0..Lmax.
- `d.windows` are normalized weights within each band. The default C^kappakappa / variance minimizes variance
  for an amplitude of the fiducial shape. `d.cov` is a Gaussian forecast for real reconstructions with independent
  multipoles and an fsky mode count. For survey data use simulation covariance and account separately for masks,
  filtering, transfer functions, foregrounds and correlations with other spectra. These weights do not model
  mode coupling. A cross-spectrum here is between two lensing estimates.

The realized CMB on the observed sky differs from the theory spectra, and changes the response and N1 of all the bands
together. RDN0 does not remove this. **With theory CMB spectra in the model, `d.cov` is therefore too small**, and the
bands are correlated with the measured CMB spectra. Correcting with the CMB spectra measured on the same maps removes both to
leading order. So also in a joint fit, multiply the likelihood of the CMB spectra by that of the bands with `marginalize=True, cmb=cmb_hat,
same_sky=True` (below). The alternative is the full covariance of the bands and CMB spectra from simulations.
The spectra `cmb_hat` should have the calibration of the maps of the lensing: its error enters the prediction as that of the signal
and N1 in the data, and cancels to first order.

For lensing alone, marginalizing over Gaussian CMB spectra shifts both the prediction and covariance
(as in the lensing-only likelihood of [Planck 2018 VIII](https://arxiv.org/abs/1807.06210)). With measured noise- and foreground-subtracted
CMB spectra `cmb_hat` in raw units and their covariance `V` in D units, use

```python
model = d.theory(clkk, cmb_hat)                   # keep cmb_hat fixed as clkk varies
cov = d.cov + d.cmb_covariance(V)
d.save_cmblikes("mydata/lens_only", data, marginalize=True, cmb=cmb_hat, cmb_cov=V)
```

Order V by the keys of `d.dcmb`, then by l from zero. For binned CMB data, propagate the same interpolation or
smoothing model through the mean and covariance. Omitting `cmb` centers the correction on the fiducial spectra.
Omitting `cmb_cov` uses `d.cov_cmb`, a Gaussian estimate for the same sky fraction and least noisy maps used for
each field, with independent multipoles. Errors of calibration and foregrounds are correlated between multipoles and can
matter more. These terms are only added to the default covariance, not to one from simulations (`cov=`).

The remaining covariance of the lensing and CMB spectra is neglected. RDN0 removes the part from the disconnected noise, and
the measured CMB spectra that from the response. The part from the lenses is negligible for Planck
([Schmittfull et al. 2013](https://arxiv.org/abs/1308.0286)), but for CMB-S4 neglecting all the covariance can underestimate
some parameter errors by tens of percent ([Peloton et al. 2017](https://arxiv.org/abs/1611.01446)).

If `cmb` is measured on the same sky, `cmb_covariance` adds too much. The reconstruction responds to the same realized
CMB, so its sample variance cancels in the difference. For one field with signal C and noise N, a fraction
N (C + 2N) / (2 (C + N)^2) of the CMB variance at each l remains. `d.cov_cmb_same_sky` is this part for all the fields,
for spectra from the same maps as the lensing (with these noise levels, multipoles and sky area):

```python
cov = d.cov + d.cov_cmb_same_sky
d.save_cmblikes("mydata/lens_only", data, marginalize=True, cmb=cmb_hat, same_sky=True)
```

This corrects only the CMB term. `d.cov` is that of a Gaussian reconstruction with independent multipoles, but the estimate is
quadratic in the CMB, and its noise at different L comes from the same CMB modes. This gives a small positive correlation
of all the bands, important only for wide bands or the total amplitude: in [simulations](validation.md) at lmax 3500 the
error of the lensing amplitude is 13-19% larger than from `d.cov` with measured CMB spectra, and 15-33% with theory spectra.
The known terms that RDN0 leaves, each a few percent of the variance of a wide band, are

- the non-Gaussianity of the noise for a Gaussian CMB: the connected contractions of the eight fields;
- the product of a lens mode and noise in one spectrum, with the CMB correlated by the same mode in the other (the
  counterpart of the type B trispectrum of [Peloton et al. 2017](https://arxiv.org/abs/1611.01446));
- the correlation of the noise at L and L' by the lens mode L - L', as the CMB is anisotropic for fixed lenses;
- the sample variance of the lenses in N1, `(W + dkk) V (W + dkk)^T - W V W^T` with W the windows and V = 2 C^2 / ((2L +
  1) fsky), about 1%.

`d.simulated_cov()` has all of these, from flat-sky simulations of the same estimator on a small box, scaled to the survey by its
Gaussian errors. This assumes that the covariance relative to the Gaussian one does not depend on the area, a mask or uneven depth, which is
[approximately true](validation.md):

```python
s = d.simulated_cov(400)                          # box= (radians), mask=, depth= for others than a uniform periodic box of 10 degrees
s.amplitude_error(d.theory(), same_sky=True)      # (ratio to that of d.cov, error): how much it matters
d.save_cmblikes("mydata/lens_only", data, cov=s.cov_same_sky, marginalize=True, cmb=cmb_hat, same_sky=True)      # s.cov with theory spectra
```

400 simulations take 12 s (T) on four cores at lmax 3500, and give the variances to 7%. It still leaves out foregrounds, transfer
functions, and the coupling of the bands by the real mask. For real data use your own simulations, treated as the data, each with its own RDN0 and measured
CMB spectra (in the units of `cmb_correction`):

```python
s = d.sample_cov(cl_sims, N0=rdn0_sims, cmb=cmb_sims)        # the same object; or QuadraticLensing.simulated_cov, from maps
```

`s.cov` and `s.cov_same_sky` are for theory and measured CMB spectra, with the errors `s.error()` of the finite number of simulations and
the factor `s.hartlap` of the inverse. `s.mean` is that of the debiased bands: compare it to `d.bin` of the lenses of the simulations.
It includes the biases of higher order in the lenses, which for T at 6 muK-arcmin and lmax 3500 are about 1% at L = 200 and 3% at L = 1000 (`rec.N2` and
`rec.N2_M`): give them as `bias=` if they matter. A `cov` given to `save_cmblikes` is the total covariance: nothing is added to it, except
the term of `cmb_cov` if that is also given. Keep the correlations between the bands if it is smoothed (they are broad and positive), and allow for
the finite number of simulations in its inverse (Hartlap et al. 2007, Sellentin & Heavens 2016).

The writer needs at least two bands with zero weight below L = 2. It converts convergence to Cobaya PP units
by multiplying by 2/pi. In a joint fit, `calibration="A_planck"` implements the convention of dividing model
CMB spectra by a common map calibration y squared in the linear correction. To first order in y - 1 this is the 1/y^4
scaling of signal + N1, to about 2% (BB and the perpendicular spectra are fixed, and the lensed spectra stand for the
gradient ones). Supply the parameter and its prior in Cobaya. It does not model separate calibrations of polarization
or of different maps.

### Masks and uneven depth

`rec.N0(depth=...)` has the N0 of maps of uneven depth and a mask with one isotropic filter. `PatchReconstruction` has all of
the quantities above for this and for the optimal filters, as averages over independent patches of uniform depth
([Mirmelstein, Carron & Lewis 2019](https://arxiv.org/abs/1909.02653)). In patch p, with a fraction f_p of the sky, the
estimate of kappa is multiplied by a weight w_p,L that depends on the filter:

| `filter` | weight w_p |
|---|---|
| `"isotropic"` | m_p^2, for maps multiplied by a mask m and one filter for the mean depth |
| `"cmb"` | R_p / mean(R): the maps are filtered with the inverse of their covariance, with the noise of each pixel, and the estimate is divided by one response |
| `"kappa"` | C / (C + N_p) R_p / Rbar_p: as `"cmb"`, but a second Wiener filter normalizes the estimate and weights it by the signal-to-noise of the lenses. Rbar_p and N_p are the means of R_p and N0_p at `Leff` = 40-90 |

The power spectrum of the weighted estimate is divided by the effective area `A_L = sum_p f_p w_p^2` (`.area`). Then with the N0 and N1 of
each patch,

```
N0 = sum_p f_p w_p^2 N0_p / A,      Var(C_L) = 2 / (2L + 1) sum_p f_p w_p^4 (C + N0_p + N1_p)^2 / A^2
```

and N1, the templates and the matrices of the likelihood are averages like N0. `"cmb"` weights the area by the
inverse noise variance, so where the lenses are above the noise it throws away area. For equal areas at noise variances spread evenly in the
log over a factor of 11, the variance of the kappa-filter at L = 50 is 0.68 of that of `"cmb"` for EB at 5 muK-arcmin (lmax 4000), 0.80 for TEB and 0.96 for T, and
they are equal to 2% at L > 800.

```python
p = hiphi.PatchReconstruction.from_maps(exp, var, mask, "TEB", wpix=pixel_areas)     # exp: the mean depth; var: relative noise variance of the pixels
p = hiphi.PatchReconstruction(exp, fsky=[0.05, 0.2], depth=[0.3, 1.5], fields="TEB")  # two areas of different depth
N0, fsky_eff = p.N0(), p.fsky_eff
d = p.likelihood_data(edges)                       # as above, for the bands of the filtered estimate
```

Pixels are grouped by the depths of T and P (areas with only one of them apart), and N1 and the matrices of the likelihood are calculated for
`n1_nodes` = 3 depths and interpolated. The template of a foreground is the average of that of each patch, here point sources for
an estimator of `"T"`, with the spectrum of the bias in kappa for a source trispectrum S^4 constant in L:

```python
L = np.arange(p.Lmax + 1)
Ts = p.average(lambda r: np.abs(r.response("src") / r.response()) ** 2 * (L * (L + 1)) ** 2 / 4)
model = d.theory(clkk, cmb) + S4 * d.bin(Ts)        # or add sigma^2 of a Gaussian prior on S4: cov + sigma2 * np.outer(d.bin(Ts), d.bin(Ts))
```

The patches neglect the edges of the mask and changes of the depth within the width of the CMB filters, which matter most at low L
(see [validation](validation.md#quadratic-estimates-from-masked-maps)): the response in simulations gives the correction. `hiphi.iterative.QuadraticLensing` makes the estimates from maps, and has the
`PatchReconstruction` for their noise: see [Masks and uneven depth](simulations.md#masks-and-uneven-depth).

## Model of iterative reconstruction

`hiphi.IterativeLensing(exp, fields, n_iter=4)` is the usual analytic model of iterative (MAP) reconstruction. Each step
rebuilds the estimator, filter and true response from the CMB lensed only by the residual C^phiphi (1 - W), with W =
C^phiphi / (C^phiphi + N0) of the previous step, and the lensing B modes from E modes that the survey does not measure,
which cannot be removed (`unresolved_E=False` leaves them out: N0 is then 10-14% too low for EB at 1 muK-arcmin, 1.4 in polarization, and
lmax 1000, and 2% at lmax 2000).

```python
it = hiphi.IterativeLensing(exp, "EB", n_iter=4)
N0_qe, N0_it = it.N0s[0], it.N0s[-1]
N1_qe, N1_it = it.N1(flat=True, step=0), it.N1(flat=True)   # L = 0..Lmax
```

It keeps every step (`it.steps`, each a `Reconstruction`), their N0 (`it.N0s`) and Wiener filters (`it.Ws`; `it.W` the
last), the residual spectrum `it.clpp_res` and the partially delensed spectra `it.spec`. `it.N1()`, `it.N2(Ls)` and
`it.N2_M(Ls)` use the partially delensed spectra in the filter, weights and response and the residual lensing spectrum in
the trispectrum (as in Legrand & Carron 2022; `lenses="full"` for the full C^phiphi). Do not use `it.rec.N1()`, that of
the bare last step with the full C^phiphi: for deep polarization it is up to an order of magnitude too large. The
reconstructions that delens the CMB go to `Lmax_delens` (default max(Lmax, 2 lmax)). Pass `tracers=hiphi.LensingTracers(...)`
to include external tracers of the lenses ([iterative.md](iterative.md#other-tracers-of-the-lenses)), and call `it.rho2()`
for the squared correlation of the combined estimate with the true lenses (with N0 + N1 by default).

For deep polarization N0 + N1 is too high, by 2-4% for EB at 1-0.5 muK-arcmin and lmax 2000, and there the power of the residual B modes in the filter is 4-8% below `it.spec["len_BB"]` at l < 1000. The
model has residual lenses that are independent of the CMB, but the lens modes with the largest errors are those that make few B modes from the E modes
of the observed sky. `dN, dBB = it.noise_correction()` has the corrections of both to first order, from the pairings of the E modes with one
crossing (N1 is the other one). The noise is N0 + N1 + dN, for example in `it.rho2(N1=it.N1(flat=True) + dN)`, and the residual B modes are
`it.spec["len_BB"][:len(dBB)] + dBB`, without the internal-delensing bias of the same data ([validation](validation.md#map-reconstruction)). Do not add N1 to N0 in the iterations without dBB: it is worse than leaving out both.
There is no N^(3/2) or bispectrum of the lenses for this model (`N32`, `bispectrum` are of a `Reconstruction`).

**Dependence on C^phiphi.** A likelihood needs the change of the spectrum of the MAP estimate for a sky with another C^phiphi, with the solver
and normalization fixed. For C^phiphi (1 + a) the residual lenses, `(1 - W) phi` and `W` times the noise of the estimate, change by

    dS = (1 - W)^2 a C^phiphi + W^2 dN0,

where dN0 is due to dS in turn. So the noise changes even where W is close to 1.

- With a fixed noise bias (`N_mc`, or N0 + N1), the mean spectrum changes by a C^phiphi + dN0 + dN1, from `dN0, dN1 = it.noise_derivatives(edges)`
  for a in bands of lens multipoles. The noise is lensing B modes to a large part: d ln N0 / d ln C^phiphi is 0.4 for EB at 0.7 muK-arcmin (1 in
  polarization) and lmax 2000, and 0.4-0.5 at 1.55 muK-arcmin (2.2 in polarization) with a beam of 30 arcmin and lmax 1000.
- With the [realization-dependent noise](iterative.md#realization-dependent-noise-of-the-map-estimate) of the MAP estimate most of this is subtracted.
  What is left is of the order of N1. One part of it is the N1 of the first term, `mat @ (a (1 - W) C^phiphi)` for `mat = it.N1(matrix=True)[1]`, which
  already has one factor 1 - W, with W = 0 for the lenses above `Lmax_delens`. Other terms are as large: for 10% more lensing in the case with a beam
  of 30 arcmin this part is 0.3% of N, of 0.9% left in simulations. For the likelihood measure what is left in paired simulations with different
  lensing power.

## Lower level

`Reconstruction` combines these pieces, which return unnormalized quantities: for estimators x and y the bias of the
normalized cross-spectrum is N_L / (R^x_L conj(R^y_L)).

```python
import numpy as np
import hiphi

exp = hiphi.Experiment(delta_T=6.0, fwhm=1.4, lmin=30, lmax_T=3000, lmax_P=3000)
lmax = exp.lmax
spec = hiphi.spectra.camb_spectra(2 * lmax)            # needs camb; or supply your own spectra (C^phiphi to 2 lmax)
NT, NP = exp.noise()
Ctot, Cg, Cp = hiphi.spectra.matrices(spec, lmax, NT, NP, perp=True)  # observed, response and perpendicular matrices
F = hiphi.inverse_filter(Ctot, exp.lmin, exp.lmax_T, exp.lmax_P, joint=True)
gmv = hiphi.lensing(lmax, Cg, F, "TEB")                # GMV lensing estimator; curl=True for the curl estimator

lb = hiphi.LensingBiases(gmv, gmv, Ctot, Cg, Cperp=Cp)
R = lb.response().real
L = np.arange(len(R))
with np.errstate(divide="ignore", invalid="ignore"):   # R_0 = 0
    norm = np.where(R != 0, 1 / R ** 2, 0.0)          # phi normalization; times (L(L+1))^2/4 for kappa
N0 = lb.N0u().real * norm
n1u, dn1 = lb.N1u(spec["pp"], matrix=True)
N1 = n1u.real * norm
```

`hiphi.set_nthreads(n)` sets the threads of the transforms and kernels (default `OMP_NUM_THREADS`, else all cores).
