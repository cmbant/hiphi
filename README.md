# qebias

Fast biases of CMB quadratic estimators with general separable weights, on the full sky and the flat sky:

* the response R_L, the Gaussian bias N0 and the first-order bias N1 (with the N1 matrix dN1_L / dC^phiphi_L'),
  for lensing and curl estimators from temperature, polarization or both (GMV) or Hu-Okamoto pairs, estimators of
  other fields (amplitude modulation or patchy tau, polarization rotation, point sources) with their lensing N1,
  cross spectra of two estimators, and any other estimator that is a sum of products of filtered spin-weighted maps;
* the second-order biases N2 (pair bias, `FlatN2` / `rec.N2`) and N2_M (mean-squared bias, `FlatKernels.N2_M` /
  `rec.N2_M`) on the flat sky: the ring of two second-order links whose lens legs are contracted with each other,
  and the power spectrum of the second-order conditional mean;
* the true (non-perturbative) response of any estimator, with the lensed gradient spectra and the perpendicular
  gradient spectra of polarization (Lewis, Challinor & Hanson 2011), flat-sky or full-sky (CAMB >= 2.0.6, from
  [CAMB PR 238](https://github.com/cmbant/CAMB/pull/238)), so that
  estimators are normalized by their actual response rather than by 1/N0.

The full-sky N1 at all L costs about as much as a flat-sky calculation: the two estimator points are integrated over
their separation, the lens position over the sphere (truncated where that is harmless), with exact rows from
one-dimensional Wigner transforms at low L. The flat-sky N1 at all L (`FlatSkyBiases.N1u`, same interface and
output as `LensingBiases.N1u`) uses the same method in the plane, with fast Fourier and Hankel transforms in place of
spherical transforms (more than twice as fast), and the per-multipole flat-sky calculation at a few low L.

## Install

```bash
pip install -e .[camb]      # numpy, scipy, ducc0 and camb (used for the CMB spectra unless you give your own)
pip install -e .[examples]  # with camb, matplotlib and jupyter, for the example notebook
pip install -e .[test]      # with pytest and camb
```

Python >= 3.10. The OpenMP C kernels are built at install time, or compiled at first use, so a C compiler (gcc or
clang) is needed at one of the two (tested on Linux). The install-time build uses `-march=native`: set
`QEBIAS_NATIVE=0` when installing for a different CPU (e.g. a cluster whose compute nodes differ from the login
node). The full-sky gradient spectra and the exact second-order response of N2 need a CAMB with
[PR 238](https://github.com/cmbant/CAMB/pull/238) (2.0.6), which may not yet be on PyPI: with CAMB 2.0.5 or older the
flat-sky gradient spectra are used, and N2 uses the lensed gradient spectra.

## Quick start

```python
import qebias as qb

exp = qb.Experiment(delta_T=6.0, fwhm=1.4, lmin=30, lmax_T=3000, lmax_P=3000)
rec = qb.Reconstruction(exp, "TEB", Lmax=3000)   # GMV lensing; CAMB spectra are computed (and cached) if none given
R = rec.response()                        # true response, including the perpendicular spectra
N0, N1 = rec.N0(), rec.N1()               # kappa normalization (norm="phi" for phi), L = 0..Lmax; N1: minutes
N2 = rec.N2([100, 300, 1000])             # flat-sky N2 at chosen L
# N32 = rec.N32([100, 300, 1000], qb.LensBispectrum(), tabulate=True)      # N^(3/2) (minutes), or with your own bispectrum B(L1, L2, L3)

pol = qb.Reconstruction(exp, "EB", Lmax=3000, spec=rec.spec)
x = rec.cross(pol)                        # GMV x polarization: x.N0(), x.N1(), x.N2(Ls)
```

`Lmax` (the largest reconstruction multipole) defaults to 2 lmax. With lmax = 3000 the full-sky N1 at all L <= 3000
takes about 0.5, 1.6 and 3.3 minutes for T, polarization and GMV on three threads (longer with `matrix=True`), and N2 at two
multipoles 2, 3 and 9 s (default nq=(32, 16), dl=30 at this lmax). The example notebook `examples/biases.ipynb` computes N0, RDN0, N1, N2
and N2_M and plots them, and runs map-level quadratic and MAP reconstructions and the Monte Carlo RDN0 and N1 on
simulations.

N2 uses the exact second-order lensing response when the spectra include CAMB's lensed gradient-gradient spectra
(`spec["gradgrad"]`, which `camb_spectra` adds with a CAMB that has `get_lensed_gradient_gradient_cls`, from
[CAMB PR 238](https://github.com/cmbant/CAMB/pull/238)): the lens-averaged second-derivative tensor of the CMB
correlations in place of the gradient spectra. `rec.N2(Ls, f2="grad")` uses the lensed gradient spectra instead
(as before); for the SO-like example that changes N2 by up to 4% at 100 <= L <= 2000 (1-2% at most L) and is 1.2-1.5 times faster.

`Reconstruction(exp, fields="TEB", curl=False, spec=None, Lmax=None, perp=True, weights=None, perp_weights=False,
joint=None, est=None, camb_pars=None, spec_lmax=None, field=None, pairs=None, exp_grad=None,
noise_cross=None, symmetrize=False, weights_kw=None, **camb_kw)`: `spec` is a dict of spectra
as returned by `spectra.camb_spectra` (or None for CAMB, using `camb_pars` or `camb_kw`); the weights of lensing
estimators use the lensed gradient spectra (`weights="unl"`, `"len"` for unlensed or lensed); `perp_weights=True`
also puts the perpendicular spectra in the weights (then N0 = 1/R again); `est` takes any `Estimator` instead.

`Experiment(delta_T, fwhm, lmin=2, lmax_T=3000, lmax_P=3000, pol_factor=sqrt(2), lmin_P=None, N_T=None, N_P=None)`:
white noise of depth `delta_T` (muK-arcmin; `pol_factor * delta_T` for polarization) deconvolved by a Gaussian beam of
`fwhm` arcmin, or noise spectra `N_T`, `N_P` (arrays from l = 0, beam-deconvolved, e.g. with 1/f noise or residual
foregrounds; each replaces the white noise of its field). Temperature uses lmin..lmax_T, polarization
lmin_P..lmax_P (`lmin_P` defaults to `lmin`); l < 2 is never used.

**Your own spectra.** `spec` is a dict of raw C_l from l = 0 (not D_l), in the units of the noise (muK^2 for
`Experiment` depths in muK-arcmin): `len_TT`, `len_EE`, `len_BB`, `len_TE` (noiseless lensed CMB spectra; the
`Experiment` noise is added automatically),
`grad_TT`, `grad_EE`, `grad_BB`, `grad_TE` (lensed gradient spectra, the non-perturbative response; unlensed spectra
give the leading-order one), optionally `perp_EB`, `perp_TB` (perpendicular gradient spectra, with the sign
convention of the `spectra` module docstring, minus those of Lewis, Challinor & Hanson App. C), `unl_*` for
`weights="unl"`, `pp` (raw C^phiphi_L, not [L(L+1)]^2 C_L / 2pi; needed for N1 and N2) and `gradgrad` (CAMB's
gradient-gradient spectra, for the exact N2). The default CAMB model is H0 = 67.5, ombh2 = 0.022, omch2 = 0.122,
mnu = 0.06 eV, tau = 0.055, As = 2.1e-9, ns = 0.965 with non-linear lensing (`lens_potential_accuracy=4`); keywords
(`H0=70`, ...) or `camb_pars` change it. Results are cached in `$QEBIAS_CACHE` (default `~/.cache/qebias`), and
`qb.set_nthreads(n)` (default `OMP_NUM_THREADS`, else all cores) sets the threads of the transforms and kernels.

**Other fields and Hu-Okamoto pairs.** `field` is one of `qb.FIELDS`: `"lens"` (default), `"curl"`, `"amp"`
(amplitude modulation, delta X = x X for T and Q +- iU), `"tau"` (patchy screening, X -> exp(-tau) X), `"rot"`
(rotation, Q + iU -> exp(2 i alpha)(Q + iU), alpha in radians) or `"src"` (unresolved point sources, delta
<T(n) T(n')> = S(n) delta(n, n'), temperature only, S in muK^2 sr); tau has the opposite response to amp. Their weights use the lensed spectra and they are normalized by their linear
response to the field (with the lensed spectra), which is all that is needed for a field that vanishes under the null
hypothesis; N0, the lensing N1 (non-perturbative in the lenses, as for lensing) and the second-order `rec.N2` and
`rec.N2_M` are as above. `rec.response(field)` gives cross-responses (e.g. the source response of a lensing estimator, for bias
hardening) and `rec.primary_lensing()` the lensing bias |R^phi/R|^2 C^phiphi of a non-lensing estimator that adds to
its N1 (`rec.cross(other).primary_lensing()` the corresponding cross-spectrum, e.g. tau x phi). The unnormalized
estimators are maximum-likelihood scores (half of Tbar^2 for src), so with optimal weights (the joint inverse-covariance
filter of the fields used, weights equal to the response spectra) the unnormalized N0 equals the response and the
unnormalized cross-responses are symmetric. `pairs="TT,TE,EE,EB,TB"` (any subset) builds Hu-Okamoto estimators from
separately filtered fields, each pair XY taking both orderings (EB: the plain B leg with the weighted E, and the plain
E with the weighted B when the weights have C^BB); these are the conventional separable approximations (TE in
particular is not the optimal TE-only estimator, which mixes the two orderings through C^TE), so for them N0 and the
response differ, and the normalized N0 is N0u / R^2.

```python
tau = qb.Reconstruction(exp, "TEB", field="tau", spec=rec.spec)
N0_tau, N1_tau = tau.N0(), tau.N1()        # norm applies only to lensing and curl: tau is not rescaled
rot = qb.Reconstruction(exp, field="rot", pairs="EB", spec=rec.spec)
R_src = rec.response("src")               # point-source response of the GMV lensing estimator
```

In simulations (`maps.mc_n1`, full sky, 1 muK-arcmin, `30 <= l <= 500`, 80-130 groups) the lensing N1 of the
polarization rotation estimator (N1 from 13% to -17% of N0) agrees with `rec.N1()` within errors of 0.2-0.9% of N1
for L >= 30, the cross-spectrum of the GMV and polarization lensing estimators within 0.4-0.6% (1e-3 N0 higher at
L >= 400, the size of the second-order terms), and the temperature amplitude and point-source estimators and the
temperature x polarization lensing cross-spectrum, whose N1 is below 0.6% of N0 there, within errors of 1-3e-4 N0.
**An amplitude (or tau) estimator with BB pairs is different**: the lensing B modes are of first order in the
lenses, so when the observed B modes are mostly lensing the second-order lensing biases `rec.N2` (pair) and
`rec.N2_M` (mean squared) are comparable to N1. For the polarization amplitude estimator at 1 muK-arcmin and lmax 500
the simulated bias (`maps.mc_n1`, which contains N1 and N2 but not N2_M, as its two skies share lenses but not the
CMB) exceeds N1 by 0.10 N0 at L < 30 and 0.02 N0 at 30 <= L < 100, and `rec.N1() + rec.N2(Ls)` reproduces it
(chi^2 = 7.6 for six bands, 1370 for N1 alone; for the BB pair alone, 30-90 times its N1, to 2% or better); for a
single sky N2_M adds 0.15 N0 at L = 15. With `pairs="EE,EB"` both are below 4e-4 N0. `rec.N1()` warns when more than
30% of the B power in the band is lensing: add `rec.N2` and `rec.N2_M`, or leave the BB pair out with `pairs=`
(e.g. `"TT,TE,EE,EB,TB"`, with `joint=True` for the joint filter). A lensing estimator hardened against `"amp"` is
not affected (with or without BB pairs its simulated N1 agrees with `rec.N1()`), and the BB pair of the polarization
lensing estimator, with a weight of half a per cent, gives most of its N2 (1e-3 N0 at L < 30).
`tests/mc_n1_check.py run --ests rot:EB,amp=EE+EB,amp=BB,TEBxEB ...` runs these ensembles.

**Bias hardening and crosses.** `rec.hardened("src")` (or `("src", "amp")`, any fields) is the bias-hardened
reconstruction: the estimator minus the quadratic estimators of those fields with the same filter, weighted per L
so that the response to each of them vanishes (Namikawa, Hanson & Takahashi 2013); it is a `Reconstruction` like any
other (response, N0, N1, N2, crosses). For temperature source hardening the response and N0 agree with plancklens
(`ptt_bh_s`) to 3e-6. In flat-sky simulations (`mc_n1_flat`, lmax 2000, 1 muK-arcmin, 160 groups) the N1 of the
GMV estimator hardened against sources (7-34% of N0) agrees with `rec.N1()` within errors of 0.7-1.6% of N1. `rec.cross(other)` also accepts estimators with different lmax (the one with the smaller lmax
is padded with zeros, `estimators.pad`), giving the biases of their cross-spectrum to the smaller Lmax.

Sources with a common shape are hardened against with a profile, `rec.hardened(qb.Profile(u_l))`: the source field adds
`u_l1 u_l2` times itself to the covariance of the temperature multipoles `l1`, `l2` (`u_l` from `l = 0` to lmax; a beam-deconvolved
point source has `u_l = 1`, which is `"src"`; for clusters, for example, the square root of their power spectrum; Sailer, Schaan & Ferraro
2020). `Reconstruction(exp, "T", field=qb.Profile(u_l))` is the estimator of the source field itself.

**Different maps for the two legs.** `Reconstruction(exp, "T", exp_grad=exp2)` makes the gradient leg from a second map with its
own noise, multipole cuts and inverse-variance filter (`exp2`), e.g. a map cleaned of foregrounds, and
`symmetrize=True` takes the mean with the maps exchanged. `noise_cross` is the noise that the maps have in common: `None` for the
same map with other cuts (e.g. a lower `lmax_T` for the gradient leg), `0` for independent noise, or cross-spectra `(N_T, N_P)`. The
response, N1 and N2 depend on the maps only through the filters, and N0 and RDN0 on the four covariances (`rec.Ctot[i, j]`). In
the same way `rec.cross(other, noise_cross=0)` is the cross-spectrum of reconstructions from maps with independent noise. The map-level
functions then take a tuple of maps for each field (`qe_alm(rec, (t1, t2), (e1, e2), (b1, b2))`), and for a cross-spectrum a
pair of skies.

```python
cut = qb.Experiment(delta_T=6.0, fwhm=1.4, lmin=30, lmax_T=2000, lmax_P=3000)
rec2 = qb.Reconstruction(exp, "T", spec=rec.spec, exp_grad=cut)              # gradient leg to l = 2000
splits = rec.cross(rec, noise_cross=0)                                       # two maps with independent noise
```

**Shear and dilation.** Estimators from a part of the angular dependence of the temperature weights, which can be less sensitive to
foregrounds. There are two kinds. For both, the response, N0, N1 and map-level functions are those of the actual weights, as for any estimator.

- `Reconstruction(exp, "T", weights="shear")` or `"dilation"`: the angular moments m = 2 and 0 of the full-sky weights at fixed
  `l1 + l2`, orthogonal in `l1 - l2` on the sphere (Carron & Lewis 2024) apart from the effect of the band limits at L near lmax. `moments.moment`
  writes them as sums of 21 (shear) or 17 (dilation) separable terms, with no flat-sky or `L << l` approximation in the angular
  dependence. The sum approximates only the best dependence on `l1 + l2`, which affects the noise. Its functions are fitted to the spectra: `rec.est.efficiency` is the least possible variance
  for this moment over that of the sum, about 0.9 or more for `L <= lmax / 2`, lmax of 600 to 6000, noise of 0.5 to 30 uK arcmin and beams of 1 to 10 arcmin (`weights_kw=dict(basis="full")` is closer to 1, and slower).
  `weights_kw=dict(sources="src")` (or a `Profile`) gives shear weights whose response to these sources vanishes, in total and at
  each `l1 + l2` away from the band limits; it is zero at the highest L (above 1.4 to 1.9 lmax), where cancelling the response to sources leaves less
  than 1% of the information. They use only the multipoles up to the last one with `C_l / Ctot_l` above 5% of its maximum (`min_signal`), as
  more multipoles would increase the noise; lmin of about 30 or more is best. At low L this is much less sensitive to errors in the assumed profile than
  hardening, `Reconstruction(exp, "T", weights="shear").hardened("src")`, which only cancels the total response but often has a lower noise.
- `weights="squeezed-shear"` or `"squeezed-dilation"`: the approximate weights of the flat-sky limit `L << l`, with `C_l` a continuous
  function (its slope enters), applied to full-sky maps (Schaan & Ferraro 2019; for the shear on the full sky Qu, Challinor & Sherwin 2023;
  the dilation is written by analogy; `estimators.squeezed`). They have 2 terms and 1, so they are faster (flat-sky N1 at lmax 3000 in 13 s, against 41 s for the 21 terms of `"shear"`, on 4 cores), and at low L their noise is similar to that of the moments (within
  about 6%). At higher L they are not orthogonal to isotropic signals, and the noise is infinite where the response goes through zero.

**Dependence on the CMB spectra.** `qb.cmb_derivatives(rec, edges)` returns the derivatives of ln R^2 (the response squared, as it enters
the power spectrum) and of N1 with respect to the CMB
spectra in bands of `l(l+1) C_l / 2 pi`, for a fixed estimator and normalization, as needed to marginalize over the
CMB spectra in a lensing likelihood (`n1=False`: the response only, a fraction of a second for each band and spectrum;
N1 takes two evaluations of `rec.N1(flat=True)` for each). `Reconstruction(exp, est=rec.est, spec=other)` gives the
biases of the same estimator for a sky with other spectra.

**Dependence on the lensing spectrum.** `qb.lensing_derivatives(rec, edges, camb)` (`camb` a `qb.CambLensing` with the model of
the spectra) returns the total derivatives of ln R^2 and N1 with respect to ln C^phiphi in bands of the lens multipole, for a fixed
estimator and normalization. Unlike `rec.N1(matrix=True)` they include the change of the lensed gradient spectra. For an SO-like T
reconstruction at lmax 1000, 10% more lensing power lowers R^2 by 0.9% at L <= 100, and dN1 / dlnC^phiphi is 0.91-0.97 of N1 (0.4% and
0.99-1.00 for EB).

**Iterative (partially delensed) reconstruction.** `spectra.CambLensing(lmax)` keeps a CAMB model and returns the
spectra lensed by any residual lensing spectrum, `spectra(clpp_res)` (lensed, lensed-gradient and gradient-gradient
spectra from CAMB with that C^phiphi; `pp` stays the full spectrum, `pp_res` is the residual).
`qb.IterativeLensing(exp, fields, n_iter=4)` iterates the usual analytic model of iterative (MAP) lensing
reconstruction: each step rebuilds the estimator, filter and true response from the CMB lensed only by the residual
C^phiphi (1 - W), W = C^phiphi / (C^phiphi + N0) of the previous step, plus the lensing B modes from E modes that the
survey does not measure, which cannot be removed (`unresolved_E=False` leaves them out: N0 is then 12-17% too low for EB
at 1.4 muK-arcmin and lmax 1000, 2% at lmax 2000). In MAP simulations C^pp / (C^pp + N0 + N1) predicts rho^2 within about
1% at L < 700 for that lmax 1000 case and within 1-4% at L = 30-1000 for a LiteBIRD-like survey with a 13' beam; at
lmax 500 it is too optimistic above L of about 200. It keeps every step (`it.steps`, each a
`Reconstruction`, to `Lmax_delens`), their N0 (`it.N0s`), the Wiener filters `it.Ws` (`it.W` the last), the
residual spectrum `it.clpp_res` and the partially delensed spectra `it.spec` (e.g. `it.spec["len_BB"]`, the
residual lensing B modes). `it.N1()` is the N1 of the iterative estimator: the quadratic-estimator N1 with the
partially delensed spectra in the filter, weights and response and the residual lensing spectrum in the trispectrum
(as in Legrand & Carron 2022; `lenses="full"` for the full C^phiphi), with `matrix=True` the derivative with respect
to the full C^phiphi at fixed W; `it.N1(step=k)`, `it.N0(step=k)` those of step k (0: the quadratic estimator).
`it.N2(Ls)` is its N2 in the same sense. (`it.rec.N1()` and `it.rec.N2(Ls)` of the bare last step would instead use the full
C^phiphi, which is too large by up to an order of magnitude for deep polarization.)
The reconstructions that delens the CMB go to `Lmax_delens` (default max(Lmax, 2 lmax)), so a small output `Lmax`
does not cut the delensing short; `camb=` (a `CambLensing`), `camb_pars=` or CAMB keywords choose the model.
`qb.iterative_N0(...)` returns just `(it.N0s, it.rec)`. Any `Reconstruction.N1` or `N2` takes `clpp=` (the lensing spectrum
in the trispectrum), and `N1` takes `flat=True` (the flat-sky N1 at all L, same output, more than twice as fast; L <= 30 come
from the exact full-sky rows, as the unnormalized flat-sky N1 (`FlatSkyBiases.N1u`), or that normalized by the full-sky response, is
24% (T) to 48% (EB) high at L = 2 and 1-2% at L = 10):

```python
it = qb.IterativeLensing(exp, "EB", n_iter=4)
N0_qe, N0_it = it.N0s[0], it.N0s[-1]
N1_qe, N1_it = it.N1(flat=True, step=0), it.N1(flat=True)   # L = 0..Lmax
```

With the same (lensed rather than lensed-gradient) spectra in the response and `unresolved_E=False`, the iterated N0 agrees with plancklens
(`n0s.get_N0_iter`) to 1e-4 for temperature and polarization (1 muK-arcmin, 1 arcmin, lmax 3000); the
lensed-gradient response used here changes the quadratic-estimator N0 by up to 3% for temperature and 1% for polarization. Four steps at lmax 3000
take a few seconds.

**Simulations.** `maps.qe_alm(rec, tlm, elm, blm)` evaluates the (unnormalized) estimator on harmonic coefficients
(ducc0/healpy layout; fields the estimator does not use may be None, a larger lmax is truncated) of the unfiltered
fields, with the beam and pixel window divided out, in the units of the spectra (muK). `rec.normalize(xbar)`
normalizes it, and `fields2=(tlm2, elm2, blm2)` gives the symmetrized estimator of two skies (realization-dependent
N0, Monte Carlo N1). `maps.gaussian_alm(rec.Ctot)` makes Gaussian T, E, B coefficients, `maps.alm_power` power
spectra of either layout. `flatsky.maps` has the same on a periodic box (`FlatGrid`, `qe_flat`, `gaussian_teb`,
`annular_power`, `annular_average`; pass a `FlatGrid` to `qe_flat` to reuse the product grid and interpolated weights
over an ensemble):

```python
from qebias import maps
grid = maps.GLGrid(2 * rec.lmax + rec.Lmax, rec.Lmax, thin=True)     # reuse the geometry over simulations
k = rec.normalize(maps.qe_alm(rec, *maps.gaussian_alm(rec.Ctot, rng=1), grid=grid), "kappa")
ratio = maps.alm_power(k) / rec.N0()                     # one Gaussian simulation: 1 within the noise
```

`rec.RDN0(cl_data)` is the semi-analytic realization-dependent N0, `N0[Chat, C] + N0[C, Chat] - N0[C, C] = N0[Chat] -
N0[Chat - C]` (`2 N0[Chat, C] - N0[C, C]` when `N0` is symmetric in its covariance slots),
from the measured total spectra `Chat` of the data maps entering the estimator (a dict with the active spectra from
`TT`, `EE`, `BB`, `TE` and optionally `TB`, `EB`, and for two different data maps `ET`, `BT`, `BE` where they differ, e.g. from `maps.alm_power`, or a TEB matrix; optional `cl_model`
replaces `rec.Ctot` as the simulation spectra); it equals `rec.N0()` for `Chat = rec.Ctot`
and removes N0 to first order in the mismatch between the data and model spectra (also `CrossReconstruction.RDN0`,
and `FlatSkyBiases.RDN0u(Ls, cl_data, cl_model=None)` on the flat sky; a spectrum the estimators use that is missing
from either dict raises rather than counting as zero, and each need only reach the cut of its fields, e.g. `EE` to
`lmax_P` when that is below `lmax_T`, plus one multipole on the flat sky).
The Monte Carlo version, `4 <|x[d, S]|^2> - 2 <|x[S, S']|^2>` over simulations `S, S'`, uses `fields2`:
`maps.mc_rdn0(rec, d, [(S1, S2), ...])` returns it and its error (also for `rec.cross(other)`; the filtered leg maps
of the data and of each pair are kept over the three products, which is 1.3-2 times faster; `cache=False` uses
15-35% less memory); on a periodic box
`flatsky.mc_rdn0_flat(rec, d, sims, box, edges)` gives its band powers, and `flatsky.normalize_flat(rec, xbar, box)`
uses the spherical response by default. `response="flat"` (or `flatsky.flat_response()`) uses the flat-sky
response instead, which differs from the spherical one at L of a few (large boxes); for a unit-response box
estimate at the per-mille level supply a lattice calibration from simulations via `response(rec, n, box, shift)` to
the flat normalization and MC helpers. Spherical noise curves can differ substantially at low L. The lattice must reach the estimator's lmax
(`normalize_flat` warns otherwise) and the annuli must stay within the output band.
`maps.split_power(rec, [d1, d2, ...])` (`flatsky.split_power_flat` on a box) is the power spectrum from at least 4 splits of the data
with independent noise, using only products of four different splits (Madhavacheril et al. 2021): it has no bias from the
noise, whatever its spectrum. The Gaussian bias left is that of the sky, `rec.cross(rec, noise_cross=0).N0()`, with the
realization-dependent `RDN0` of the same object (for the mean cross-spectra of the splits) or
`maps.mc_rdn0(rec, splits, sims, splits=True)`. `maps.mean_field(rec, sims)` returns the Monte Carlo mean field of
the normalized estimates in two halves, one for each side of a power spectrum; `splits=True` is for simulations of the splits,
and `split_power(..., mean_field=(mf1, mf2))` subtracts them.
`maps.mc_n1(rec, same, diff)` (`flatsky.mc_n1_flat` on a box) is the Monte Carlo N1, `2 <|x[S_phi, S'_phi]|^2> -
2 <|x[S, S']|^2>`, from pairs of simulations with independent CMB and noise that share the lenses (`same`) or do not
(`diff`). With `X_ak = lens(u_k, phi_a) + n_k`, `same = [(X11, X12), (X21, X22)]`, `diff = [(X11, X22), (X21, X12)]` and
`group=2` the Gaussian part of the power cancels within each group (`MAPLensing.simulate(rng, phi=phi)` makes such
skies). It contains all orders in the lenses: at second order the pair bias `rec.N2` (but not `rec.N2_M`, since the
skies of a pair do not share the CMB), which `tests/mc_n1_check.py report --n2` adds to the prediction. The lenses must reach `2 lmax`, the modes that source N1, or the comparison is with `rec.N1(clpp=...)` of the
simulated lensing power, and for polarization the unlensed CMB should reach well beyond `lmax` (`lmax_unl`): the
lensed gradient spectra in the response of `rec.N1()` include the B modes lensed from E modes at higher multipoles
(at lmax 150 with the unlensed CMB and lenses cut at 300 the simulations follow the N1 with unlensed response
spectra, up to 7% lower). For polarization on the full sky at 1 muK-arcmin and `30 <= l <= 1000`, where N1 is 9-29%
of N0, 70 groups agree with `rec.N1()` within their errors of 0.2-0.4% of N1 in ten bands from L = 30 to 1000 (the GMV
estimator likewise; the curl estimators, whose second-order pair bias `rec.N2` is -(4-8)e-4 N0, to that precision
once it is added: chi^2 = 8.9 for eleven bands instead of 33);
with the lenses scaled by 1/4 the simulations agree with the first-order N1 at the same precision. 40 groups on a 20
degree box at lmax 2000 agree within 1.2-2.7%. `tests/mc_n1_check.py` runs these ensembles (about 25 s a group on the
full sky), and `tests/mc_response_check.py` measures the lensing and curl responses from lensed simulations (the
polarization response agrees to 0.05-0.13% at L >= 100, and the exact L = 1 responses within errors of 0.5-1%).

**Lens bispectrum: N^(3/2).** `rec.N32(Ls, B)` (and `rec.cross(other).N32(Ls, B)`) is the bias of the power spectrum of first
order in the bispectrum of the lenses, from large-scale structure and post-Born lensing (Boehm, Schmittfull & Sherwin 2016), on the flat sky
with the non-perturbative responses. `B(L1, L2, L3)` is a function of arrays of multipoles, the bispectrum of the convergence (or of
phi or the deflection: `bnorm=`). `B = qb.LensBispectrum()` is the usual model: large-scale structure with the non-linear spectrum and the fitted
kernel of Gil-Marin et al. (`fit="GM"`) or Scoccimarro & Couchman (`fit="SC"`), or the tree-level kernel
(`fit="tree"`; `fit="linear"` also with linear spectra), and the post-Born bispectrum of
Pratten & Lewis (2016), from CAMB spectra. The two parts partly cancel; `B.lss(L1, L2, L3, fit=)`, `B.postborn(L1, L2, L3)` and `B.terms(...)`
(by the side with the second-order field) give them separately, and `rec.N32(Ls, B.select("lss", "tree"))` the bias from one of them. With it the bias of the cross-spectrum with the true lenses reproduces the result of Fabbian, Lewis & Beck (2019) for
a CMB-S4-like survey, LSS and post-Born separately, to 3-5% for TT and EB at 40 <= L <= 1000 (`tests/test_lens_bispectrum.py`). For a slow function `tabulate=True`, or one
`qb.TabulatedBispectrum(B, Lmax)` for several calls (B must then be defined to 2 Lmax; median error 1e-4, 0.5% for 95% of the triangles). `parts=True`
returns separately the mean term (one estimator at first and one at second order in the lenses, `FlatKernels.N32_M`) and the pair term
(a ring of a first- and a second-order link, `flatsky.n32.FlatN32`). RDN0 removes neither (it does remove the
terms with a third-order link, which only change the lensed spectra).
`rec.N32_cross(Ls, B)` is the bias of the cross-spectrum with an external field a, such as galaxies, `(1/2) int_q R(L; q, L - q) B`, with B the bispectrum
of two lens modes and a (L3). For lmax 3000 and 12 multipoles it takes 1.5 minutes for T and 6 for GMV on two threads.
In simulations with lenses of local type, `kappa = g +- alpha (g^2 - <g^2>)` (`tests/mc_n32_check.py`, 390 sets of 20 degree boxes,
lmax 1000, 1 muK-arcmin), the cross-spectrum bias is 0.998 +- 0.007 of the prediction and the pair term 1.000 +- 0.013 for GMV (chi^2 = 6.6
and 14.2 for 7 bands; for T alone 1.05 +- 0.07 and 1.2 +- 0.5). For an SO-like T reconstruction with an LSS bispectrum from a fit to simulations
it is about -2.5% of C^kappakappa, reduced to about -0.4% at 200 <= L <= 1000 with the post-Born bispectrum.

**N1 from other fields.** `rec.bispectrum().N1(Ls, cl, field)` is the flat-sky N1 from the power of any field of `FIELDS`, e.g. the bias of
a lensing or curl power spectrum by field rotation (`"curl"`, with cl the spectrum of the curl potential) or birefringence (`"rot"`).
With `"lens"` it agrees with `rec.N1()` to 0.5% at 100 <= L <= 1000 (1-2% at L = 10). Gaussian curl
deflections in simulations give 0.995 +- 0.006 of it for EB and 1.14 +- 0.11 for T.

**Reconstruction bispectra.** `k = rec.bispectrum()` (or `rec.bispectrum(y, z)` for three reconstructions, at
multipoles L1, L2, L3 respectively; `rec.cross(other).bispectrum(z)` is `rec.bispectrum(other, z)`) gives the
flat-sky kernels of the biases of reconstruction bispectra
(`flatsky.bispectrum.FlatKernels`), for any estimators (lensing, curl, non-lensing fields, bias-hardened or custom).
On a triangle of multipoles `(L1, L2, L3)`, with `norm="kappa"` (default; `"phi"` or `"deflection"` also supported;
non-lensing fields are left unscaled):
`k.R(L1, L2, L3)` is the second-order mean response, `N^(2)_{x a b} = R C^{a' a}_{L2} C^{b' b}_{L3}` (for lens
fields `kinds=(a', b')`, default `("lens", "lens")`; `L2` and `L3` may also be 1D arrays at fixed scalar `L1` for a
single batched C/OpenMP call; requires response spectra and `gradgrad` to `lmax + max(L2, L3)`, so pass a larger
`spec_lmax` whenever `max(L2, L3) > spec_lmax - lmax`); `k.S(L1, L2, L3, field="lens")` is the first-order
response of the pair cumulant, `N^(1)_{x y a} = S C^{field, a}_{L3}`; `k.T0(L1, L2, L3)` is the Gaussian
bispectrum of the reconstructions; `k.pair_kernels(L1, L2, L3, rec.clpp)` returns the normalized `(qv, wq, K, Q)`
pair-loop kernels (`N^(2)_P = Q C^{kappa a}_{L3}`, `N^(3/2)_P = int_q K(q) B^{phi phi a}(q, -v3 - q, L3)`);
`k.T2(L1, L2, L3, rec.clpp)` is the normalized coupled N1 triple cumulant `N^(1)_T`; and `k.N2_M(Ls, rec.clpp)`
(also `rec.N2_M(Ls)`) is the second-order mean-squared power-spectrum bias `(1/2) int_q R2_x conj(R2_y) C^pp C^pp`,
with both lens modes q and |L - q| cut to `qmin <= q <= qmax` (default qmax max(2 lmax, lmax + 2000), at least the
lmax + 2000 of N2: stopping at 2 lmax is 5-20% low for lmax of a few hundred). The loop kernels (`pair_kernels`, `T2`, `N2_M`) need `clpp` to their largest lens mode and raise when it
stops earlier (pass a smaller `qmax` to truncate deliberately).
`k.vectors(L1, L2, L3)` constructs wavevectors `(v1, v2, v3)` of lengths `L_i + shift`
summing to zero (`v1` along `+x`, `v2` in the upper half-plane, `v1 x v2 >= 0`): for parity-odd combinations (e.g. one
or three curl/rotation legs) an odd permutation of `(L1, L2, L3)` reverses the triangle orientation and flips the sign
of the kernel, and the curl potential is minus that of Robertson & Lewis (2023). By default `R`, `S`, `T0`,
`pair_kernels`, `T2` and `N2_M`
normalize with the grid response (`resp=` accepts a single 1D response array or `(R_x, R_y, R_z)` with optional `None`
entries; vanishing responses, such as the full-sky temperature curl at `L = 1`, give `0.0`).
The unnormalized wavevector counterparts `k.pair_loops(v1, v2, rec.clpp)` (returning `(qv, wq, Ku, S3u)`),
`k.T2loop(v1, v2, rec.clpp)` and `k.N2_Mu(Ls, rec.clpp)` are also exposed; divide by the responses `R_x(L1) R_y(L2)`
(times `R_z(L3)` for `T2loop`, using `R_x(L) conj(R_y(L))` for `N2_Mu`) and apply `qb.field_norm` per leg to normalize. The default polar grids
give about 1% (`pair_kernels`, `T2` and `N2_M` use a coarser one than `R`, `S`, `T0`; set `nr`, `nphi` to choose), worse as a multipole approaches 2 lmax; `grid="cart", dl=...` converges smoothly as `dl^2`. All kernels use an OpenMP C backend.

```python
k = rec.bispectrum()                    # exact second-order response when the spectra have gradgrad
print(k.R(300, 200, 400), k.S(300, 200, 400), k.T0(300, 200, 400))
v1, v2, v3 = k.vectors(300, 200, 400)
qv, wq, Ku, S3u = k.pair_loops(v1, v2, rec.clpp)
T2u = k.T2loop(v1, v2, rec.clpp)
```

`k.terms(L1, L2, L3, rec.clpp, bispectrum=B)` combines the kernels into the terms of the bispectrum of three
reconstructions (except the rings of three lens-induced covariances, a six-dimensional integral that is small on large scales:
`lensing_biases/code/triple_ring.py`), or with `tracers=[C^{kappa a}]` or `[C^{kappa a}, C^{kappa b}]` of two reconstructions and a tracer or one and two
tracers: a dictionary of the signal, the second-order means `M`, the response of the noise to a lens `P1`, the noise skewness
`T0`, `T1`, and the pairs with lens-induced covariances only (`P2`, `P32`), with the sums before (`raw`) and after (`rd`)
realization-dependent subtraction. `qb.maps.rd_bispectrum(qe, bispectrum, data, sims, tracer=None)` is that subtraction for
any function `qe(X, Y)` of two skies and any trilinear (binned) bispectrum estimate, on the flat or the full sky.

**Iterative (MAP) reconstruction from maps.** `qebias.iterative.MAPLensing` finds the maximum a posteriori lensing
potential of T, E, B data on the full sky (packed alm) or a periodic flat box (`sky="flat"`, n x n Fourier grids in
the `flatsky.maps` conventions), as in Hirata & Seljak (2003) and Carron & Lewis (2017). The remapping uses ducc0 (spin synthesis with deflected angles on the
sphere, NUFFT on the flat sky), the Wiener filter is solved by conjugate gradients (`cg_method="auto"`, for isotropic noise: when the
largest C_lensed / N at the cut of the used T or E data exceeds 30, the Jacobian-weighted delensing preconditioner
`"delens"` in data space if polarization is used, or `"data"` with isotropic `(C_lensed + N)^-1` for T alone;
otherwise `"whitened"` in the unlensed frame), the
gradient includes the geodesic correction on the sphere. For isotropic noise the mean field (`mf="analytic"`, the
default) is the gradient of the average of `(1/2) ln det Cov(phi)` over lenses with the power spectrum of `phi`; it is
exact near `phi = 0` and within about 5% of simulations at `L >= 100` for the `phi` of a MAP estimate. `mf="linear"` is the `phi = 0`
response alone, 4-5 times too large at the true `phi` for deep `E`, `B` data cut at `lmax = 500` but
indistinguishable at `lmax = 3000`; `mf="none"` leaves the mean field out. It starts from the Wiener-filtered quadratic estimate (`init="qe"`,
or `"newton"` / `"zero"`) and minimizes with L-BFGS:

```python
import numpy as np, qebias as qb
from qebias.iterative import MAPLensing

exp = qb.Experiment(delta_T=1.0, fwhm=1.0, lmin=30, lmax_T=3000, lmax_P=3000)
n, box = 512, np.radians(15.0)
mp = MAPLensing(exp, "TEB", sky="flat", n=n, box=box)                 # lmax_unl = lmax + 500, Lmax = lmax
(t, e, b), phi_in = mp.simulate(rng=1)    # lensed CMB + noise for this solver (lmax_sim: unlensed CMB to higher l)

res = mp.run(t, e, b, n_iter=8)           # phi[0]=0, phi[1]=QE start, phi[2:]=L-BFGS; res.info: J, gnorm, cg
it = mp.forecast(n_iter=6)                # IterativeLensing(exp, "TEB", 6, Lmax=mp.Lmax, Lmax_delens=mp.Lmax)
kappa_hat = res.normalized()              # final step: kappa with approximately unit response (mp.expected_response(); a few % at lmax >= 2000)
b_tmpl = res.b_template()                        # lensing B-mode template [D(phi) (0, E_wf, 0)]_B
Lb, rho = mp.correlation(res.phi[-1], phi_in, edges=np.arange(100, 3001, 100))   # rho^2 ~ C^pp / (C^pp + N0 + N1)
```

`mp.simulate(rng, phi=None, lmax_sim=None, omega=None)` draws the unlensed CMB and `phi` from the solver's spectra,
lenses on a grid fine enough for the remapping and adds the noise model's beam, pixels and noise; it returns
`(data, phi)` with `data` in the layout `run(*data)` takes (`None` for unused fields), for isotropic and pixel noise
alike. `omega` adds a curl potential to the deflection (null tests, curl responses); with `phi` given, calls with
the same seed share the unlensed CMB and the noise, so that differences isolate the effect of the lenses.
`mp.band_power(a, b, edges)` and `mp.correlation(a, b, edges)` give band powers and cross-correlation coefficients
of lensing coefficients in the solver's layout on either sky.
On the full sky (`sky="full"`, the default), the same calls take packed `alm` arrays (`maps.alm_power(kappa_hat)`
contains signal and noise). Compare the power of the error on calibrated modes with
`it.N0(norm="kappa") + it.N1(norm="kappa")` as a forecast. `fields` defaults to `"TEB"`, as for `Reconstruction`.
The sphere operator works on a Gauss-Legendre grid thinned in longitude towards the poles (`CurvedLensingOp(...,
thin=True)`, a third fewer points with the same quadrature) with `ducc0`'s general-point syntheses. The remapped
field is not band limited (order k in the deflection reaches `lmax_unl + k Lmax`): the solver's grid has band
`lmax + lmax_unl + Lmax`, and a `CurvedLensingOp` or `FlatLensingOp` used directly for simulations needs the same
(their default band `lmax_dat + lmax_unl` gives lensed B modes wrong by tens of percent). `mp.forecast()` is the
`IterativeLensing` model with `Lmax_delens=mp.Lmax`, needed whenever `mp.Lmax < 2 * mp.lmax` so that both delens the
same range of L. `mp.expected_response()`, the default of `res.normalized()`, is the same model for the sky that the
solver assumes, without E modes above `lmax_unl` and lenses above `Lmax`, and with the E modes above `lmax` that the solver
recovers from the lensed B modes. It matters for deep polarization at low `lmax`: for `EB` at `lmax=1000` and 1.4-4.2 μK′
polarization noise the response in simulations is within 6% of it for L < 700 and 10% up to L = 1000, and up to 55%
above `it.W`; at 0.7 μK′ it is 14% below at L = 700-1000. Use `mp.empirical_response` if that is not enough. Note that `res.b_template()` is built from the same
B map used to reconstruct `phi`, so subtracting it from that map carries the usual internal-delensing bias.

For masked skies and anisotropic pixel noise, pass a pixel noise model `noise=` (`CurvedPixelNoise.healpix`,
`CurvedPixelNoise.gl`, custom `ducc0` ring geometries, or `FlatPixelNoise`, with diagonal or 2x2 Stokes pixel
inverse-variance maps zeroed in masked pixels and per-multipole beams `gaussian_beam`) to `MAPLensing` and pass real
pixel maps `t=T, q=Q, u=U` to `run()`. With `cg_method="auto"` the solver chooses the Wiener-filter method
(`mp.describe()` says which method and preconditioner are in use, and the memory of its factors):

- flat-sky `"EB"` with every pixel observed to at least 1% of the peak weight (smooth depth variation, no cut):
  `"whitened"`, 2 to 10 times faster there than the two dual methods;
- other shallow data: pixel-space dual `"data"` (peak-depth Woodbury with an exact low-l block);
- other deep flat-sky `"EB"`: `"dual_fcg"` with strip blocks for a cut along one direction without large holes (2 to 4 times faster there), and
  the Jacobian-weighted delensing dual `"delens"` otherwise;
- high-S/N flat-sky `"T"`/`"TEB"`: `"dual_fcg"` with strip-block and tile preconditioners (below);
- high-S/N curved `"T"`, `"TEB"` and `"EB"`: `"dual_fcg"` (for `"EB"` on HEALPix maps with `lmax_dat > 2 nside`,
  `"whitened"` if `lmax_unl = lmax_dat` and otherwise `"delens"`) with a per-m ring-block preconditioner
  (`prec="multigrid"`/`"ring"`), also for beam-limited `T`/`TEB` cuts (ring-block `"whitened"` CG is equivalent at
  `phi = 0` but needs 100+ iterations, or fails, at a lensed `phi`). HEALPix maps need `nside` of at least `lmax / 2`
  there (above 2.5 `nside` the solver warns), and an unmasked constant depth on HEALPix is treated as pixel noise, since its
  quadrature is not exact.

The ring-block preconditioner factors the azimuthally averaged noise coupling per m, with dense blocks at low l and a
hierarchical low-rank (HODLR) factorization above (packed into a lower-triangular C/OpenMP forest for fast batched and
single-vector solves). Each field gets its own multipole cap, covering all multipoles with C_l/N_l > 2 up to
`lmax_dat`; `ring_lmax` (an `int`, a `(l_T, l_P)` tuple or a dict) caps them to save memory. Masks that are
axisymmetric about some axis, including tilted cuts, use one ring-block axis. If it is the axis of the map, compact holes are added
through low-rank Woodbury corrections; a hole includes its apodized edge, up to 0.3 of the typical weight of the ring, but at
least 10% of its pixels must have less than 0.03 of it, so that moderate variations of the depth do not count (spin 0 for `T`, and pure-E spin 2 for `Q`/`U` when the holes are deep and
resolved; large HEALPix hole masks automatically switch to an orthonormal per-hole Karhunen-Loève low-rank basis with
colatitude-clustered capacitance preserving cross-hole ring coupling). Two intersecting circular cuts, such as a tilted
declination band intersected with a Galactic cut, use a two-axis multiplicative Schwarz sweep (with a corner correction
for high-S/N `T`/`TEB`), and 2-6 separate roughly circular patches use a block-Jacobi preconditioner. For eligible curved ring solves with full-rank reference covariance
and zero beam below multipole 2, at lensed `phi`, `"dual_fcg"` solves for the perturbation about the `phi = 0` solution by restarted flexible GMRES, with the `phi = 0`
solution cached per data map (seeded by `qe_start`) and, for polarization, a delensing correction to the preconditioner.
At `phi = 0`, Monte Carlo mean-field simulations (`mf="hybrid"`/`"mc0"`) are batched through the shared ring-block
operator. Apodizing rotated cuts by 1-2 degrees avoids a HEALPix pixel-staircase slowdown. The solver warns when the Wiener
filter does not reach `cg_tol`.

Masks of any other shape (survey footprints with irregular edges, Galactic masks that follow the emission) use the
multilevel tile preconditioner of `iterative/curvedtiles.py`. Overlapping tiles a few wavelengths `2 pi / lmax` across,
along the mask edges and over the holes, solve for the signal that the data leave undetermined there, from the
correlation functions of the signal; a smooth projection does the same deep inside the mask, and larger scales are left to
the same problem at half the resolution, down to a dense matrix at `l <= 48`. `prec="multigrid"`, which `MAPLensing` selects
by default at high S/N (`WienerFilter` does not: pass it there), takes it when the mask has regions that the ring blocks do
not describe and that contain a circle of radius `pi / l`, with `l` the highest multipole with `C_l/N_l > 2`: edges that
wave by more than that, holes in a tilted cut or between two cuts, separate patches with holes. Round patches get
ring blocks each; if they are within 10 degrees of a common axis, but not to that accuracy, only with S/N above 1000 at the
cap of the blocks and less than half of the sky observed, as this needs more memory than the tiles. Holes in a cut about the
axis of the map stay with the ring blocks up to a radius of `14 pi / l` and about 3000 modes in all. The two-axis sweep is
also replaced for `T` with sharp edges, and for all fields from `l = 1000`, where it needs much more memory, but not if the
S/N per mode at the cap of the blocks is above 3000, where the tiles are slow or fail; in that case, and for polarization alone,
masked regions that the blocks do not describe are allowed up to a radius of `2 pi / l` (`pi / l` for a cut about the axis of the map).
Variations of the depth without masked pixels are left to the ring blocks. `prec="tiles"` always uses it (if there are
masked pixels or varying depth) and `prec="ring"` never; `ring_lmax` caps it as it caps the ring blocks. It needs beams and
spectra without zeros between `l = 2` and the cap, no signal in `T` below `l = 2`, and no T-B or E-B correlation; without these a warning says that an
irregular mask is left to the ring blocks. `Q` and `U` enter by their mean weight only, so that very unequal weights cost
iterations. The set-up time and memory grow with the length of the edges in units of the smallest wavelength. On 4 cores, for a footprint
with an irregular edge (`fsky` 0.44) and 3000 holes at nside 2048, 6 muK-arcmin in `T` and a 1.4' beam, to a tolerance of 1e-5:

| `phi = 0` solve, `lmax_dat=3000` | set-up | iterations | solve | peak memory |
|---|---|---|---|---|
| `T` | 1.5 min | 54 | 7 min | 6 GB |
| `EB` | 1 min | 14 | 2 min | 8 GB |
| `TEB` | 2.5 min | 53 | 16 min | 12 GB |

The number of iterations grows slowly with the S/N per mode of `T` at `lmax_dat`: 53 at 5 and at 100, 68 at 700, about 100 at
2000; at 2e4 it does not converge. With such an S/N at the cut, raise `lmax_dat` towards the beam scale. For `EB` the depth
matters: 27 iterations at 2 muK-arcmin in `T` (nside 1024, `lmax_dat=2000`, 1.4' beam).

On the flat sky `"dual_fcg"` handles any footprint, holes, apodization and depth map with two kinds of block
(`iterative/flatstrip.py`), chosen automatically. *Strip blocks* are the counterpart of the ring blocks: for a weight
that depends on one pixel axis (or one diagonal) only modes along that axis couple, and each block, over T, E and B
together, is inverted exactly (up to modes of S/N below 0.1 in power, which are left out); a patch bounded along both axes (a rectangle or a diamond) uses the two strips of its
peak weights in a symmetric sweep. When the strips leave out part of the unobserved area (more than 5% of the bounding
rectangle, or a hole of radius above 2 pi / l, with l the highest multipole of S/N above 1), overlapping square *tiles* of pixels around
the edges and holes are added between the strips. Smaller holes and moderate depth variation are left to the conjugate
gradients, which they slow little. At a lensed `phi` the solver is the perturbation FGMRES about `phi = 0` of the
sphere. On a 15-degree box (n = 256, 4' beam, lmax 1500, tolerance 1e-6, four cores):

| footprint | fields, depth | set-up | `phi = 0` | lensed `phi` |
|---|---|---|---|---|
| sharp rectangular patch | `T`, 3 muK-arcmin | 0.4 s | 39 iterations, 0.6 s | 8 outer, 2 s |
| the same | `T`, 1 muK-arcmin | 0.5 s | 89, 1.6 s | 8, 3 s |
| the same | `TEB`, 3 muK-arcmin | 2 s | 39, 3 s | 15, 16 s |
| disc | `T`, 3 muK-arcmin | 3 s | 52, 2 s | 8, 7 s |
| the same | `T`, 1 muK-arcmin | 3 s | 105, 5 s | 8, 11 s |
| the same | `TEB`, 3 muK-arcmin | 15 s | 58, 10 s | 15, 50 s |
| irregular outline and island, 30 holes, depth varying by 2.3 | `T`, 3 muK-arcmin | 8 s | 72, 4 s | 8, 9 s |
| annulus | `T`, 3 muK-arcmin | 16 s | 69, 4 s | 8, 10 s |

The set-up (for the unlensed and the lensed covariance) is done once per `MAPLensing`. The strip blocks are dense: 21 MB
for `T` and 80 to 190 MB for `TEB` at this size, growing as the cube of `lmax * box` (3.4 GB for `EB` on a 45-degree box
at 6 muK-arcmin and lmax 3000); the tiles take 30 to 160 MB,
growing with the length of the edges. For `T` on a disc at n = 512 and lmax 3000 the solves take 53 iterations (12 s)
and 20 outer iterations (62 s). `prec="iso"` selects the earlier pixel-dual solver, which does not converge on
high-S/N patches. Deep `"EB"` on a patch bounded along both axes keeps `"delens"`, whose
iterations are cheap on the flat sky: it takes several times more of them but less time at a lensed `phi`. At `phi = 0`,
mean-field simulations are batched as on the sphere. A masked MAP run for `T` on the disc, with its mean-field
simulations, converges in 42 s.

`dev/compare_lensit.py` compares the flat-sky filter and MAP with [LensIt](https://github.com/carronj/lensit); results in
`dev/lensit_comparison.md`.

The solver subtracts the masked QE mean field at the starting point. By default (`mf="hybrid"`) it combines a one-time
signal-only control-variate Monte Carlo mean field at `phi = 0` (`res.mf0`, `res.mf_qe`, reusable across realizations)
with the finite-`phi` analytic response at the mean depth of the observed area; `mf="mc"` evaluates a `phi`-dependent Monte Carlo mean field with common
random numbers at every iteration:

```python
import ducc0, numpy as np, qebias as qb
from qebias.iterative import CurvedPixelNoise, MAPLensing, gaussian_beam

nside, lmax = 64, 128
hb = ducc0.healpix.Healpix_Base(nside, "RING")
th, ph = hb.pix2ang(np.arange(hb.npix())).T
mask = (np.abs(np.cos(th)) > np.sin(np.radians(20.0))).astype(float)      # |b| > 20 deg Galactic cut
aniso = 0.6 + 0.8 * (0.5 * (1.0 + np.sin(th) * np.cos(ph)))               # anisotropic scan depth
ninv_T = mask * aniso * (4.0 * np.pi / hb.npix()) / (10.0 * qb.spectra.ARCMIN) ** 2
noise = CurvedPixelNoise.healpix(nside, lmax, ninv_T=ninv_T, beam_T=gaussian_beam(30.0, lmax), fields="T")

mp = MAPLensing(spec=qb.spectra.camb_spectra(lmax + 100), Lmax=lmax, lmax_unl=lmax + 30, noise=noise)  # +30: T at low lmax
(T_obs, _, _), phi_in = mp.simulate(rng=1)                               # beam, pixels and noise of `noise`

res = mp.run(t=T_obs, n_iter=6, mf_sims=12, mf_seed=7)   # auto: dual_fcg + ring-block prec, mf="hybrid"
```

On a 15-degree box with 1 muK-arcmin, 1-arcmin noise and lmax 3000, setup takes ~1–4 s and a full 8-iteration `run()`
takes ~12 s for EB, ~2 s for T and ~28 s for TEB on three threads of a four-core cloud machine (16, 2.6 and 37 s with
`cg_tol_adapt=False`; 31, 5 and 64 s before the inner products avoided the BLAS thread pool: multi-threaded BLAS calls between the ducc0
transforms stall both, so prefer `einsum` to `np.vdot` in code that surrounds the transforms). Averaged over five such simulations, the squared cross-correlation with the input matches the
`IterativeLensing` prediction C^pp / (C^pp + N0 + N1) to within 0.01 in bands above L = 100 (the iterative N1 matters:
without it the prediction is 3–4% high at L > 700 for polarization); the same holds on the full sky (5 muK-arcmin,
lmax 1500), where apparent 0.01–0.02 departures at L < 100 in 3- or 5-seed averages are sample variance (the
C^phiphi ~ L^-4 weighting leaves few effective modes in the lowest bands) and vanish in larger QE ensembles (30 flat
seeds: 0.954 ± 0.005 vs 0.955 at 30–100; 9 full-sky seeds: 0.785 ± 0.005 vs 0.784). The response of the MAP estimate,
`<phi_MAP phi_in> / <phi_in phi_in>`, is within 3% of `IterativeLensing.W` (or its errors; 5% in the last band, L = 1500-2000, at lmax 2000) for lmax 2000-3000 (EB at 1.4 and 7,
TEB at 1.4 muK-arcmin), but not at lower lmax: for EB at 1.4 muK-arcmin and lmax 1000 it is about 25% higher at L = 500-700
and 60% higher at L = 700-1000 (up to a factor of 2-3 at lmax 500), although the forecast rho^2 is right, so there W must come from simulations. The unlensed band
`lmax_unl` must exceed the data band to model the power lensed into it (default lmax + 500; with
`lmax_unl = lmax` the EB power at lmax 1000 is 1.4 times too large at L > 500), and `Lmax` the lenses that matter (default lmax;
for lmax of 1000 or less take about 2000, since lenses left out bias the rest by 5% at L = 200-400), and on the flat sky
the grid must reach `lmax_unl`; unused fields are
ignored and may be passed as `None` (e.g. `mp.run(e=e, b=b)` for `"EB"`), and `cg_maxiter` adjusts the CG iteration
limit of `run()`; by default `cg_tol_adapt=True` uses an Eisenstat–Walker adaptive Wiener-filter tolerance (loose early,
tightening monotonically to `cg_tol` as the gradient drops, cutting CG iterations by ~1.5–1.7× while matching the
fixed-tolerance final `phi` to ~1e-5–1e-4); `run()` iterates until the gradient is `grad_tol` (1e-3) of that at
`phi = 0` (`res.converged`), at most `n_iter` (60) times: 3-10 for most data, 20-40 for polarization at 1 muK-arcmin and
lmax 1000; `mp.run(t, e, b, n_iter=4, init=res)` continues an earlier run (with
fresh L-BFGS memory), and `callback=f` calls `f(phi, info)` after each iteration (e.g. to checkpoint a long run; return
`True` to stop).

**Small patches: cap around the pole.** For data on a patch that fits in a circle, turn the centre of the patch to the north pole
and use only the rings and the orders `m <~ l sin(theta)` that reach it. This makes no
flat-sky approximation. `maps.CapGrid(band, radius)` replaces `GLGrid` in the functions of `maps` (with `maps.rotate_alm` for the harmonic
coefficients), and `MAPLensing(..., noise=noise, cap=True)`,
for pixels observed in a cap around the pole, uses `CapLensingOp`, which lenses the sky in the cap and leaves it unlensed
outside. For a patch elsewhere on the sky, `noise.at_pole()` gives the noise model in the rotated frame:

```python
patch = CurvedPixelNoise.healpix(nside, lmax, ninv_P=ninv, beam_P=beam, fields="EB").at_pole()
mp = MAPLensing(noise=patch, spec=spec, cap=True)
phi = patch.to_sky(mp.run(q=q, u=u).phi[-1])                              # q, u: the original full maps
```

The maps are not rotated or interpolated: the pixels, `Q` and `U` stay as they are, at arbitrary points of the cap (`PatchPixelNoise`, which
can also be given the positions of the pixels of any other map projection). Coefficients (lenses, filtered fields) are in the rotated frame, and `patch.to_sky`
and `patch.to_patch` convert them. The lensed values are from `maps.CapTransform`, a synthesis at arbitrary points of a cap by the
method of [Carron & Reinecke (2026)](https://arxiv.org/abs/2603.17166), which should be cited if you use it. It uses the authors' C++ code [capsht](https://github.com/carronj/capsht)
where that is installed (`git clone --recursive`, then `pip install`; about 1.5 times faster), and otherwise a version of the method with
the transforms of ducc0. Coefficients keep their full layout.

```python
alm = [maps.rotate_alm(a, lon, lat) for a in (tlm, elm, blm)]            # of the masked maps; lon, lat (radians): centre of the patch
grid = maps.CapGrid(2 * rec.lmax + rec.Lmax, np.radians(10 + 4), rec.Lmax)       # patch of radius 10 degrees and a margin
xbar = maps.qe_alm(rec, *alm, grid=grid)
```

The margin is for the parts of the filtered maps that spread outside the mask: the estimate changes by about 5e-3 at L = 2 and 6e-4 at L = 10-30
for a margin of 6 degrees at `lmax=1000`, and less at higher L or `lmax`. For a patch of 10 degrees radius on two threads:

| step | `lmax` | full sky | cap | gain |
|---|---|---|---|---|
| GMV quadratic estimator | 1000 | 1.18 s | 0.22 s | 5 |
| | 3000 | 17.8 s | 2.0 s | 9 |
| lensing T, E, B (`forward`) | 1000 | | | 14 |
| | 3000 | 12.4 s | 0.55 s | 23 |
| its transpose (`adjoint`) | 3000 | 12.1 s | 0.61 s | 20 |

Three iterations of `run()` for this patch (`nside=512`, `lmax=1000`, polarization at 4 muK-arcmin, one thread) take 24 s, and 153 s without `cap`.
The lenses agree to 0.4% rms (3% at L = 2-10), from the lensing of the sky beyond the cap.

The Wiener filter then solves for the data vector on the curved sky, with a preconditioner that is approximate (`prec="cap"`, chosen by `MAPLensing`):

- `iterative/capflat.py`: the same system, with the lensing by the present `phi`, on the plane of the stereographic projection, solved by conjugate gradients with 2D FFTs.
  The mask, the depth and the positions of the pixels can be anything. It is used for polarization, and for the temperature where the next one does not suit.
- `iterative/caprings.py`: exact inverses of the covariance between the observed rings, one matrix for each order `m`. It is used for the temperature in round
  patches, also with holes and varying depth, and for polarization in larger patches with a high S/N at `lmax`, where the plane is not accurate enough.

One solve at a lensed `phi` for a rectangle with 30 holes and uneven depth, to a tolerance of 1e-5 on one thread (it depends on the holes and the edge):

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

A round patch of 4 deg^2 takes 2.5 s (`EB`, 5 muK-arcmin, `lmax=3000`). A whole reconstruction with `run()` (20 iterations) takes 40 s for the first
and 3 minutes for the third of these cases.
The temperature is slow for such a mask, since its S/N is up to 1e6 at low `l` and the unobserved area then needs many iterations; round masks take a few seconds.
The solution agrees with that for lensing of the full sky to 0.2% for a patch of 3 deg^2 at `lmax=1000`; `cap=radius` (radians) with a
margin of 1.5 degrees instead of 3 gives 0.7%. By default the margin follows from `lmax` and the beam (3 degrees at `lmax=1000`
and 1.5 from 2000 for a small beam): for 5 muK-arcmin, a 1.4 arcmin beam and `lmax=3000` its effect on the lensing gradient is then below 1% of the
noise at L > 60, and 2-6% at L = 2-20.

**MAP power-spectrum debiasing and curl null tests.** From a MAP run `res` (isotropic full/flat sky or masked pixel
noise), `MAPLensing` and `MAPResult` provide a consistent two-tier debiasing workflow plus curl null tests:

- **Simulation-calibrated debiasing (recommended):**
  `cal = mp.calibrate_debias(sim_results, phi_in_list, phis_hat_b=sim_results_b, it=it, norm="kappa", edges=edges)`
  returns a `MAPDebiasCalibration` holding a matched signal normalization and total MAP noise bias, measured from
  fiducial MAP simulations:
  - isotropic skies (`mode="cross"`, single or paired sims) use `W_ref` and a fitted transfer per band.
    `cal.normalize` applies both factors. `W_cal` is the smooth diagnostic version. The calibration measures
    residual power against the input potential, averaging the two results when paired simulations are supplied.
  - masked or varying-depth skies (`mode="paired"`, pairs sharing `phi_in`): the band-power response `R_pow_pair`
    instead of a scalar `fsky`, and `N_mc = 0.5 <C[(phi_a - phi_b)/W_ref]> / R_pow_pair`.
    The centered response uses two or more independent lens realizations. The auto-spectrum also subtracts
    the calibrated common mean power. Use matched mean fields in the calibration and data.
  - `cal.N_mc_err` estimates scatter at fixed normalization and `cal.norm_err` the relative normalization
    uncertainty. `cal.calibration_covariance(res)` / `cal.calibration_error(res)` refit the normalization,
    noise and mean-power moments jointly and approximate the change in the RD correction for each deletion;
  - `cal.rdn0(res)` (or `res.rdn0(cal=cal)`) adds a realization-dependent shift computed from the data's delensed
    fields (`res.xwf` for $T, E$; `res.xbar` for $B$) at no extra Wiener-filter cost, using the full quadratic
    `N0u` kernel zero-centered on the calibration ensemble with analytic fixed-$W$ delensing feedback `1 / (1 - M_b)`.
    It has exact zero mean over the calibration simulations, cancels moderate-noise mismatches to ~1–3%, and
    reduces deep-polarization off-fiducial bias (though at deep polarization internal delensing still damps
    `xbar_B` and can modestly increase fiducial bandpower scatter);
  - `cal.debiased_spectrum(res)` (or `res.debiased_spectrum(cal=cal)`) forms the debiased spectrum. Do not subtract
    `N1` again: `N_mc` already includes it. The calibration fixes `norm`, `edges`, the MAP iteration `step` and
    `it` / `spec_res`, and refuses conflicting arguments.

  The simulations need the full lensing power of the sky: `mp.simulate` stops the lenses at `mp.Lmax` and the
  unlensed CMB at `mp.lmax_unl` unless told otherwise (for a low lmax take both to about 2000), which makes N0 about 6% too low for EB at 3 μK′ with
  lmax = Lmax = 1000 (0.7% with the arguments below). Run them with the `mf` mode of the data: `N_mc` then includes the
  Monte Carlo noise of the mean field, and nothing more is subtracted for it.

  In validation ensembles (flat EB at 1 and 5 μK′ with lmax 1200, curved isotropic EB, masked flat EB) the debiased
  spectra recovered the input within about 2σ in every band, including bands with $N_0$ up to 80 $C^{\phi\phi}$. Check new
  configurations on simulations.
- **Analytic iterative model (zero MAP sims):** `mp.map_response(it=it)`, `mp.map_n0(it=it)`, and
  `mp.map_wiener(it=it)` use the residual-lensed filter $(C_{\rm res} + N_{\rm eff})^{-1}$ (matching
  `IterativeLensing` on isotropic skies and extending to apodized masks via `<w>^2/<w^2>`), paired with
  residual-filter semi-analytic `res.rdn0(data=..., it=it)` (isotropic skies) and N1 from `it.N1()` or `mp.mc_n1(it=it)`
  (all with `norm="kappa"` by default; second example below). Use `it=` rather than `spec_res=` spectra from CAMB, which lack
  the B modes from unmeasured E. Adequate at
  moderate noise ($\ge 5\,\mu\mathrm{K}'$) or signal-dominated bands, but at deep polarization ($1\,\mu\mathrm{K}'$
  EB) or low-$l_{\max}$ EB in $N_0 \gtrsim C^{\phi\phi}$ bands—and under varying-depth masks—use `calibrate_debias`.
- **Mean-field noise bias under masks:** `res.mf_noise_bias(cal=cal)` gives a zero-extra-solve linear
  estimate using the effective masked/delensed diagonal inverse Hessian $(f_{\rm sky, eff} R_{\rm eff} +
  C_{\phi\phi}^{-1})^{-1}$ (an isotropic-Hessian approximation; within $\sim 10\%$ on tested masked flat EB);
  `ra, rb = res.split_half_mf(data)` runs two warm-started MAP solves with `res.mf0_split`.
  The half-difference measures the variation between the two solves. Their cross cancels independent
  additive mean-field noise. Check nonlinear shifts and match the simulation calibration to the estimator.
- **Curl reconstruction & null tests:** `res.delensed_curl()` evaluates the single-step delensed curl gradient from
  a `curl=False` run at zero extra WF cost (a null test; its amplitude is suppressed by internal delensing at deep
  polarization); `MAPLensing(..., curl=True, cloo=...)` jointly optimizes $(\phi, \Omega)$ with analytic and MC curl
  mean fields (`res.omega`, `res.normalized(W_curl, field="curl")`).

```python
# mp, res, t, e, b: from the flat-sky TEB example, not the masked one (forecast needs an Experiment)
edges = np.array([60.0, 120.0, 200.0, 300.0, 450.0, 650.0, 900.0, 1200.0])
it = mp.forecast()
sims = [mp.simulate(rng=i, lmax_sim=mp.lmax + 1500, Lmax_sim=2 * mp.lmax) for i in range(40)]    # (data, phi_in)
cal = mp.calibrate_debias([mp.run(*d) for d, _ in sims], [p for _, p in sims], it=it, edges=edges)
cl_kk_hat = cal.debiased_spectrum(res)                 # calibrated total noise and delensed RD correction
rdn0_plus_n1, err = cal.rdn0(res)                      # calibrated realization-dependent total MAP noise bias
curl_null = res.delensed_curl(it=it, norm="kappa")     # zero-extra-WF delensed curl null test

# without MAP simulations (isotropic noise): analytic W, realization-dependent N0 of the data and N1
from qebias.iterative import bin_spectrum
rdn0, _ = res.rdn0(data=(t, e, b), it=it, edges=edges)
n1 = bin_spectrum(mp, it.N1(flat=True), edges)
cl_kk_analytic = res.debiased_spectrum(mp.map_wiener(it=it), rdn0=rdn0, n1=n1, edges=edges)
```

**Spectra ranges.** The biases are convolutions of the spectra, and the code refuses spectra that stop too early
rather than truncating silently: N1 needs C^phiphi to 2 lmax (all lens modes coupling the CMB multipoles; pass
`Lpmax` to truncate deliberately), N2 needs C^phiphi to its largest lens mode `qmax` (default lmax + 2000) and the
response spectra to lmax + 2000 (the defaults give N2 to about 2e-4 of itself at lmax 2000 and 2e-3 at lmax 3000;
`qmax=lmax + 3000, nq=(64, 16)` gives 2e-4 at lmax 3000). `Reconstruction` computes the CAMB spectra to max(Lmax, 2 lmax, lmax + 2500).
`camb_spectra` always lenses with a CAMB calculation accurate to at least max(lmax, 2500), with a lensing margin of
500 multipoles (CAMB's default of 200 leaves the lensed BB near the end of the range wrong by about 1%).

## Lower level

```python
import numpy as np
import qebias as qb

exp = qb.Experiment(delta_T=6.0, fwhm=1.4, lmin=30, lmax_T=3000, lmax_P=3000)
lmax = exp.lmax
spec = qb.spectra.camb_spectra(2 * lmax)               # needs camb; or supply your own spectra (C^phiphi to 2 lmax)
NT, NP = exp.noise(lmax)
Ctot, Cg, Cp = qb.spectra.matrices(spec, lmax, NT, NP, perp=True)  # observed, response and perpendicular matrices
F = qb.inverse_filter(Ctot, exp.lmin, exp.lmax_T, exp.lmax_P, joint=True)
gmv = qb.lensing(lmax, Cg, F, "TEB")                   # GMV lensing estimator; curl=True for the curl estimator

lb = qb.LensingBiases(gmv, gmv, Ctot, Cg, Cperp=Cp)
R = lb.response().real
L = np.arange(len(R))
with np.errstate(divide="ignore", invalid="ignore"):   # R_0 = 0
    norm = np.where(R != 0, 1 / R ** 2, 0.0)          # phi normalization; times (L(L+1))^2/4 for kappa
N0 = lb.N0u().real * norm
n1u, dn1 = lb.N1u(spec["pp"], matrix=True)
N1 = n1u.real * norm
```

All bias methods return unnormalized quantities: for estimators x and y the bias of the normalized cross spectrum is
N_L / (R^x_L conj(R^y_L)).

Any other separable estimator can be written as a sum of products of two filtered maps ("legs", see
`qebias/estimators.py`) and used in the same way. For example, continuing from the above, an estimator of sources with a
Gaussian profile from temperature, and its response to lensing:

```python
l = np.arange(lmax + 1)
u = np.exp(-l * (l + 1) * np.radians(2 / 60) ** 2 / (16 * np.log(2)))   # profile of FWHM 2 arcmin
F_T = qb.inverse_filter(Ctot, exp.lmin, exp.lmax_T, 0)                  # temperature only
leg = qb.Leg(0, {0: u})                                                 # spin 0, u_l times the filtered T
prof = qb.Estimator([qb.Term(leg, leg, 0.5 * np.ones(2 * lmax + 1))], F_T)
pb = qb.FullSkyBiases(prof, prof, Ctot, Cg, Cperp=Cp)
N0u, R_lens = pb.N0u().real, pb.response(field="lens").real
```

## Modules

| module | contents |
|---|---|
| `estimators` | `Leg`, `Term`, `Estimator`: general separable estimators; `quadratic()` (any field of `FIELDS`, T / EB / TEB or Hu-Okamoto pairs), `lensing()`, `squeezed()` (approximate shear and dilation), `Profile` (sources with a shape), `inverse_filter()`, `teb_matrix()` |
| `moments` | `moment()`: shear and dilation estimators from the angular moments of the full-sky weights, as separable sums |
| `spectra` | white noise, `Experiment`, `matrices()` (observed, response and perpendicular TEB matrices), `camb_spectra()` (lensed, gradient and perpendicular spectra; full-sky gradient spectra with CAMB >= 2.0.6), `CambLensing` (partially delensed spectra) |
| `fullsky.FullSkyBiases` | full-sky response (to lensing, curl and, with `Clen`, the other fields), N0, N1: `N1u` (two-centre method with truncations), `N1u_lowL` (exact rows), `N1u_exact` (validation) |
| `flatsky.FlatSkyBiases` | flat-sky responses and cross-responses (lensing, curl, modulations, sources; `Clen` for the modulations), N0 and semi-analytic RDN0 (`RDN0u`) at chosen L; N1 (with the matrix) at all L (`N1u`: two-centre method, `flatsky.twocentre`, or for estimators of many terms a spline through `N1u_points`) or at chosen L (`N1u_points`) |
| `flatsky.n2.FlatN2` | flat-sky N2 pair bias for any pair of estimators (exact second-order response with `gradgrad`) |
| `flatsky.bispectrum.FlatKernels` | flat-sky kernels of reconstruction-bispectrum biases for any estimators: second-order mean response (`R`, scalar or batched in `(L2, L3)`), first-order response of the pair cumulant (`S`), Gaussian triple cumulant (`T0`), normalized and unnormalized loop terms (`pair_kernels` / `pair_loops`, `T2` / `T2loop`), and the second-order mean-squared power bias (`N2_M` / `N2_Mu`); the mean term of N^(3/2) and the bias of cross-spectra (`N32_M`, `N32_cross`), and N1 from the power of any field (`N1`) |
| `flatsky.n32` | `FlatN32`: pair term of N^(3/2) for a given lens bispectrum; `TabulatedBispectrum`: interpolation of a slow bispectrum |
| `lens_bispectrum.LensBispectrum` | bispectrum of the convergence from non-linear structure and post-Born lensing (Limber, CAMB) |
| `reconstruction.Reconstruction` | high level: estimator for an `Experiment`, true response, normalized N0 (and semi-analytic RDN0), N1, N2 (pair), N2_M (mean-squared), N^(3/2) (`N32`, `N32_cross`); CAMB when no spectra are given; `CrossReconstruction` (`rec.cross(other)`) for the biases of a cross-spectrum; `IterativeLensing` (and `iterative_N0`) for iterative reconstruction: partially delensed N0 and N1; `cmb_derivatives`, `lensing_derivatives` |
| `hybrid.LensingBiases` | driver: full-sky N1 at all L with the default truncations and exact low-L rows; the faster flat-sky N1 with exact low-L rows (`N1u_flat`) |
| `maps` | map-level evaluation of an estimator (`qe_alm`, also of two skies), for simulations (`mc_rdn0`: Monte Carlo RDN0, `mc_n1`: Monte Carlo N1, `mean_field`), and the power without noise bias from data splits (`split_power`); a list of estimators (e.g. gradient and curl) shares the transforms; `gaussian_alm`, `alm_power`, `truncate_alm` and layout conversions; `CapGrid`, `CapTransform` and `rotate_alm` for small patches |
| `flatsky.maps` | the same estimators on a periodic flat-sky box with FFTs (`FlatGrid`, `qe_flat`, also of two skies; `normalize_flat`, `mc_rdn0_flat`, `mc_n1_flat`, `mean_field_flat`, `split_power_flat`), in the conventions of `FlatSkyBiases` (`<xbar xbar*> = box^2 N0u`); products on an anti-aliased grid, reusable `FlatGrid` and conjugate-leg halving for ensembles, lists of estimators share legs; `gaussian_teb`, `annular_power` and `annular_average` for simulations and their band powers |
| `iterative` | map-level MAP lensing reconstruction (`MAPLensing`, `curl=True` joint gradient+curl): exact lensing operators on the sphere and flat sky (`CurvedLensingOp`, `CapLensingOp` for a small patch at the pole, `FlatLensingOp`), isotropic and masked/anisotropic pixel noise (`CurvedPixelNoise`, `FlatPixelNoise`), Wiener filters with Eisenstat–Walker adaptive CG tolerance, analytic and MC mean fields (gradient and curl), and MAP power-spectrum debiasing (`calibrate_debias`, `MAPDebiasCalibration`, `map_response`, `map_n0`, `map_wiener`, `map_rdn0`, `map_mc_n1`, `empirical_response`, `split_half_mf`, `mf_noise_bias`, `debiased_spectrum`) |
| `wigner` | one-dimensional Wigner transforms with ducc0 (`wig`, `wigc` and packed batches) |

## References and related codes

Please cite the papers behind the parts you use, as well as this package.

**Quadratic estimators and their biases**
- W. Hu & T. Okamoto, ApJ 574, 566 (2002), [astro-ph/0111606](https://arxiv.org/abs/astro-ph/0111606), and
  T. Okamoto & W. Hu, PRD 67, 083002 (2003), [astro-ph/0301031](https://arxiv.org/abs/astro-ph/0301031): the estimators
  for pairs of fields, on the flat and full sky.
- A. S. Maniyar et al., PRD 103, 083524 (2021), [2101.12193](https://arxiv.org/abs/2101.12193): the global
  minimum-variance (GMV) estimator.
- J. Carron & A. Lewis (2024), [2404.16797](https://arxiv.org/abs/2404.16797): spherical bispectra and quadratic
  estimators, and the shear and dilation moments on the full sky.
- A. Lewis, A. Challinor & D. Hanson, JCAP 03 (2011) 018, [1101.2234](https://arxiv.org/abs/1101.2234): the
  non-perturbative response with the lensed gradient spectra.
- M. Kesden, A. Cooray & M. Kamionkowski, PRD 67, 123507 (2003),
  [astro-ph/0302536](https://arxiv.org/abs/astro-ph/0302536): N1; D. Hanson et al., PRD 83, 043005 (2011),
  [1008.4403](https://arxiv.org/abs/1008.4403): N2.
- V. Boehm, M. Schmittfull & B. D. Sherwin, PRD 94, 043519 (2016), [1605.01392](https://arxiv.org/abs/1605.01392), D. Beck, G. Fabbian &
  J. Errard, PRD 98, 043512 (2018), [1806.01216](https://arxiv.org/abs/1806.01216), and G. Fabbian, A. Lewis & D. Beck, JCAP 10 (2019) 057,
  [1906.08760](https://arxiv.org/abs/1906.08760): N^(3/2), with post-Born lensing and for cross-correlations.
- T. Namikawa, D. Hanson & R. Takahashi, MNRAS 431, 609 (2013), [1209.0091](https://arxiv.org/abs/1209.0091): bias hardening;
  N. Sailer, E. Schaan & S. Ferraro, PRD 102, 063517 (2020), [2007.04325](https://arxiv.org/abs/2007.04325): sources with a profile.
- E. Schaan & S. Ferraro, PRL 122, 181301 (2019), [1804.06403](https://arxiv.org/abs/1804.06403), and F. J. Qu, A. Challinor &
  B. D. Sherwin, PRD 108, 063518 (2023), [2208.14988](https://arxiv.org/abs/2208.14988): the shear estimator for `L << l`.
- M. S. Madhavacheril et al., [2011.02475](https://arxiv.org/abs/2011.02475): power spectra without noise bias from data splits.
- A. Cooray, M. Kamionkowski & R. R. Caldwell, PRD 71, 123527 (2005),
  [astro-ph/0503002](https://arxiv.org/abs/astro-ph/0503002), and M. Robertson & A. Lewis (2023),
  [2303.13313](https://arxiv.org/abs/2303.13313): the curl.

**Iterative (MAP) reconstruction and delensing**
- C. M. Hirata & U. Seljak, PRD 68, 083002 (2003), [astro-ph/0306354](https://arxiv.org/abs/astro-ph/0306354), and
  J. Carron & A. Lewis, PRD 96, 063510 (2017), [1704.08230](https://arxiv.org/abs/1704.08230): the likelihood, its
  gradient and mean field, and the maximization that `qebias.iterative` follows.
- L. Legrand & J. Carron, PRD 105, 123519 (2022), [2112.05764](https://arxiv.org/abs/2112.05764), and PRD 108, 103516 (2023),
  [2304.02584](https://arxiv.org/abs/2304.02584): the power spectrum of the MAP estimate, its N0 and N1, and its debiasing.
- S. Belkner et al., ApJ 964, 148 (2024), [2310.06729](https://arxiv.org/abs/2310.06729): the curved-sky method
  with masks of [delensalot](https://github.com/NextGenCMB/delensalot).
- K. M. Smith et al., JCAP 06 (2012) 014, [1010.0048](https://arxiv.org/abs/1010.0048): iterative delensing forecasts.
- K. M. Smith, O. Zahn & O. Dore, PRD 76, 043510 (2007), [0705.3980](https://arxiv.org/abs/0705.3980): multigrid
  preconditioning of masked Wiener filters.
- M. Reinecke, S. Belkner & J. Carron, A&A 678, A165 (2023), [2304.10431](https://arxiv.org/abs/2304.10431): fast lensing
  and its adjoint with general spherical harmonic transforms.
- J. Carron & M. Reinecke, A&A 715, A168 (2026), [2603.17166](https://arxiv.org/abs/2603.17166): fast transforms for a cap
  (`maps.CapTransform`), and their code [capsht](https://github.com/carronj/capsht).

**Codes.** All spherical harmonic and non-uniform transforms are those of [ducc0](https://gitlab.mpcdf.mpg.de/mtr/ducc)
(M. Reinecke), and the spectra come from [CAMB](https://camb.info)
([astro-ph/9911177](https://arxiv.org/abs/astro-ph/9911177)). Results were checked against
[plancklens](https://github.com/carronj/plancklens), [lensitbiases](https://github.com/NextGenCMB/lensitbiases),
[LensIt](https://github.com/carronj/lensit), [lenspyx](https://github.com/carronj/lenspyx), delensalot,
[tempura](https://github.com/simonsobs/tempura) and [falafel](https://github.com/simonsobs/falafel).

## Tests

`pytest -m "not slow"` runs the quick checks (a few minutes); `pytest` adds the slow ones. The dense reference
(`tests/test_dense.py`) compares the response, N0 and N1 with brute-force linear algebra at low lmax for lensing,
curl and random general estimators, and `tests/test_fields.py` the responses and cross-responses to the other
fields (applied at map level), N0 and lensing N1 of their estimators and of Hu-Okamoto pairs; `tests/test_tempura.py`
compares the full-sky normalizations and cross-responses of Hu-Okamoto lensing, curl, amplitude, rotation and source
estimators, estimators with different filters for the legs and source profiles with tempura (pytempura) when it is installed (about 1e-5; not a requirement); `tests/test_falafel.py` compares the map-level estimators (`maps.qe_alm`: lensing, curl, amplitude, source, EB rotation and shear) with falafel when it and pixell are installed (agreement to round-off); `tests/test_qescov.py` compares temperature N1, and the flat-sky Gaussian bispectrum `FlatKernels.T0` with the exact full-sky one, with qescov when it is installed (T0: within 0.4% for triangles with a side of at least 100, 0.6% at L = 40, 40, 40);
`tests/test_n32.py` compares the N^(3/2) pair term with brute-force lattice sums (and `tests/mc_n32_check.py` the biases with simulations);
`tests/test_flat_twocentre.py` compares the flat-sky N1 at all L with the per-multipole calculation;
`tests/test_lensitbiases.py` compares the flat-sky response and N1 with lensitbiases, only when `LENSITBIASES`
points to a checkout (it is not a requirement); `tests/test_perp.py` checks the perpendicular spectra in the response and N1 (full sky against flat sky, and the full-sky
response and N1 against a direct Wigner-3j evaluation).
