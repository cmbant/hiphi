# Accuracy: simulations and other codes

What the results were compared with, and how well they agree. Most of these are in `tests/`.

## Exact calculations

- `test_dense.py`: response, N0 and N1 against brute-force linear algebra at low lmax, for lensing, curl and random
  general estimators; `test_fields.py`: the same for the other fields and Hu-Okamoto pairs.
- `test_perp.py`: the perpendicular spectra in the response and N1, full sky against flat sky and against a direct
  Wigner-3j evaluation.
- `test_flat_twocentre.py`: flat-sky N1 at all L against the calculation for each multipole.
- `test_n32.py`: the N^(3/2) pair term against lattice sums.
- `test_derivatives.py`: the derivatives of the response and N1 in the CMB spectra against differences of the same
  calculations. For a wide band and lmax 250, dN1 of `cmb_derivatives` agrees with that of the accurate N1 to 0.03% rms
  of its largest value at L > 20, and is 7-10% off at L = 2. At lmax 2000 (6 muK-arcmin), for the change of the spectra
  with cosmological parameters (as in the table below), the error of dN1 / N1 is at most 0.14% of its largest value for T and 0.05%
  for GMV; for single bands of 25-50 multipoles it is mostly 1-4%.
- `test_derivatives.py` also checks the small dipole response of TB and EB under an overall rescaling of the
  gradient spectra, and that projecting inside the Wigner integral agrees with binning the full matrices.
- `test_likelihood.py` compares `LikelihoodData.theory` with a recomputation of the response and N1 (`flat=True`)
  for the same estimator on a changed sky. It also checks the TE dependence of TB and propagation of a measured
  CMB mean and covariance (as in [Planck 2018 VIII](https://arxiv.org/abs/1807.06210)).

For the cosmology test, change (Omega_c h^2, H0) from (0.122, 67.5) to (0.1244, 66.6). The table gives the largest absolute
fractional error over the four bands with edges 8, 40, 100, 200, 301, relative to the recomputed bandpowers. It uses
6 muK-arcmin, 1.4 arcmin FWHM and l = 20–300. T is the automated test and GMV a separate run with the same cuts.

| Estimator | C^kappakappa alone | Linear correction with clkk to L = 600 | Linear correction with clkk to L = 300 |
|---|---:|---:|---:|
| T | 2.35% | 0.096% | 0.86% |
| GMV | 3.42% | 0.14% | 0.15% |

The last column holds the higher lens modes in N1 fixed. The error for GMV is mostly the second-order term
dC^kappakappa dln|R|^2, which only `order=2` has, and is 0.11% also with the changes of the gradient spectra themselves. These numbers
are for `order=1`, and test the linearization and the changes of the gradient spectra. They do not test the absolute accuracy of the fiducial N1 or a
survey pipeline.

Lensed and gradient spectra differ more in the damping tail (by 8% for TT at l = 3000). The next table has the largest
error of the complete `LikelihoodData.theory`, with N1, at lmax 3500 (separate runs, seven bands in L = 8–1000, l >= 30, 1.4
arcmin FWHM), for `order=1` without and with `dgrad_dkk`, and for the default `order=2`. The last row is not a cosmology: all the CMB
spectra change by 5%, and C^phiphi by between -20% at low L and +20% at high L.

| Change | T, 6 muK-arcmin: lensed alone | `order=1` | `order=2` | EB, 1 muK-arcmin: lensed alone | `order=1` | `order=2` | GMV, 6 muK-arcmin: lensed alone | `order=1` | `order=2` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| (Omega_c h^2, H0) as above | 0.22% | 0.01% | 0.02% | 0.09% | 0.05% | 0.01% | 0.15% | 0.02% | 0.01% |
| H0 + 1 | 0.13% | 0.07% | 0.05% | 0.04% | 0.03% | 0.01% | 0.07% | 0.04% | 0.03% |
| C^phiphi + 10%, same unlensed CMB | 0.53% | 0.11% | 0.01% | 0.23% | 0.15% | 0.05% | 0.40% | 0.24% | 0.02% |
| A_s + 5% | 0.50% | 0.72% | 0.08% | 0.65% | 0.70% | 0.16% | 0.52% | 0.67% | 0.11% |
| CMB + 5%, C^phiphi -20% to +20% | 2.2% | 2.2% | 0.6% | 2.1% | 2.0% | 0.3% | 2.1% | 2.0% | 0.5% |

The derivatives of `lensing_derivatives` agree with central differences of CAMB's spectra and of the response to 0.2% of
the largest value, and those of N1 for T and EB (lmax 2000 and 1500) to 1-2% (the perpendicular spectra are fixed in N1).

**Uneven depth.** `PatchReconstruction` with one depth has the numbers of `Reconstruction`, and with the isotropic filter the N0 of
`Reconstruction.N0(depth=...)` (to 0.1% with 32 patches). N1 from 3 depths, the default, was compared with N1 at every depth, for noise variances over a
factor of 11 and L < 2000: the largest error is 0.3% of C^kappakappa for TEB at 5 muK-arcmin (l < 3000), 0.05% for T (l < 3500).

The covariance was compared with flat-sky simulations (10 degree box, l = 100–3500, 1.4 arcmin FWHM, weights 2L + 1),
with RDN0 and the measured CMB spectra of each: 1300-4000 maps per case, in pairs with the same lenses. The bands are L =
60–199, 200–399, 400–699 and 700–1000. The table has the variance in units of that of `d.cov` (errors 0.03-0.05), the largest
correlation of two bands, and the error of the amplitude of C^kappakappa in units of that from `d.cov` (errors 0.01-0.02).

| | T, 6 muK-arcmin | GMV, 6 muK-arcmin | EB, 1 muK-arcmin |
|---|---:|---:|---:|
| Theory CMB: variance | 1.03, 1.12, 1.23, 1.23 | 0.91, 1.10, 1.11, 1.10 | 0.97, 1.22, 1.31, 1.31 |
| Largest correlation | 0.15 | 0.12 | 0.28 |
| Error of the amplitude | 1.23 | 1.15 | 1.33 |
| Measured CMB: variance | 1.08, 1.08, 1.20, 1.20 | 1.12, 1.08, 1.10, 1.08 | 1.05, 1.15, 1.13, 1.19 |
| Largest correlation | 0.13 | 0.10 | 0.19 |
| Error of the amplitude | 1.19 | 1.13 | 1.18 |
| Error from `d.cov + d.cov_cmb` (theory CMB) | 1.05 | 1.05 | 1.19 |

"Measured CMB" is the bandpowers less `cmb_correction` of the spectra of the same map. The correlation of the amplitude
with this correction is 0.26, 0.19 and 0.46 before it is subtracted, and 0.00, -0.12 and -0.04 after.

The excess was compared for T with calculations of single terms, in units of `d.cov`, for the last two bands and their covariance:

| Term | 400–699 | 700–1000 | between them |
|---|---:|---:|---:|
| Simulations with theory CMB, less `d.cov` | 0.23 | 0.23 | 0.19 |
| Realized CMB in the response and N1 | 0.04 | 0.03 | 0.03 |
| Gaussian CMB (15000 Gaussian maps after RDN0) | 0.02 | 0.04 | 0.03 |
| Lens mode and noise (type B) | 0.04 | 0.03 | 0.04 |
| Noise correlated by the lenses | 0.02 | 0.02 | 0.02 |
| Sample variance of the lenses in N1 | 0.01 | 0.01 | 0.01 |

These add up to 55-70% of the excess (the errors of the simulations are 0.02-0.03). The others were not calculated. The covariance of maps with the same
lenses, which has the sample variance of the lenses alone, agrees with the prediction within the errors, so the rest is not a
function of the lenses alone. At lmax 2000 the excess for EB at 1 muK-arcmin is larger: 57% with the measured
CMB spectra at L = 400–1000.

`LikelihoodData.simulated_cov` reproduces these at higher resolution. With 300 simulations (30-60 s on three cores) the error of the amplitude is
1.34 (theory CMB) and 1.25 (measured CMB) of that from `d.cov` for EB at 1.5 muK-arcmin and l = 100–4500, and 1.16 and 1.14 for TEB at 5
muK-arcmin and l = 100–4000, with errors of 0.05. With an apodized mask and a depth that varies by a factor of 9, relative to the Gaussian covariance with the same mask and depth, it is 1.18 and
1.12 +- 0.03 for T at 6 muK-arcmin (1.25 and 1.20 without), but the lowest band has 25% less variance than its Gaussian estimate.

## Quadratic estimates from masked maps

`iterative.QuadraticLensing` was tested at the resolution of ground-based surveys with 48 flat-sky simulations each of a disc of 17 degrees with an
apodized edge, in a box of 20 (the depth varies by a factor of 11 across it), 1.4 arcmin FWHM, and noise with a 1/f part (knees at l = 2500 in T and 700 in P): EB at 2
muK-arcmin with l = 100–4500, and TEB at 5 muK-arcmin with l = 100–3500 in T and 100–4000 in P. The lenses are used to L = 2000, and
the simulations have the lenses and unlensed CMB to l = 5000 and 4500. For the kappa-filter:

| L | 75 | 157 | 253 | 352 | 478 | 625 | 798 | 996 | 1239 | 1538 | 1839 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| EB: mean of the debiased bands / input | 0.90 | 0.94 | 0.98 | 0.99 | 0.99 | 0.97 | 1.01 | 0.98 | 0.97 | 1.00 | 1.03 |
| its error | 0.03 | 0.02 | 0.02 | 0.02 | 0.02 | 0.02 | 0.02 | 0.02 | 0.03 | 0.05 | 0.08 |
| square of `mc_response` (errors 0.02-0.05) | 0.80 | 0.90 | 0.95 | 0.98 | 0.98 | 0.96 | 0.98 | 0.99 | 0.96 | 1.00 | 0.98 |
| Variance over that of the `"cmb"` filter (errors 0.03-0.1) | 0.76 | 0.66 | 0.74 | 0.83 | 0.89 | 0.95 | 0.96 | 0.92 | 0.91 | 0.96 | 1.01 |
| the same from the patches | 0.63 | 0.66 | 0.73 | 0.78 | 0.84 | 0.90 | 0.94 | 0.97 | 0.99 | 1.00 | 1.00 |
| TEB: mean of the debiased bands / input | 0.87 | 0.94 | 0.98 | 1.03 | 1.00 | 1.04 | 1.01 | 1.04 | 0.97 | 1.02 | 0.97 |
| its error | 0.03 | 0.02 | 0.02 | 0.03 | 0.02 | 0.03 | 0.03 | 0.03 | 0.04 | 0.05 | 0.05 |
| square of `mc_response` (errors 0.02-0.06) | 0.77 | 0.92 | 0.96 | 1.00 | 0.99 | 0.99 | 0.99 | 1.01 | 0.98 | 1.00 | 0.98 |
| Variance over that of the `"cmb"` filter (errors 0.03-0.1) | 0.83 | 0.75 | 0.80 | 0.92 | 0.89 | 1.20 | 0.99 | 1.14 | 0.98 | 1.02 | 0.98 |
| the same from the patches | 0.72 | 0.75 | 0.82 | 0.88 | 0.93 | 0.97 | 0.99 | 1.00 | 1.00 | 1.00 | 1.00 |

The error of a band of one simulation is 0.1-0.4. So the normalization, N0 and N1 of the patches are right to a few per cent, except at
wavelengths of more than about a tenth of the width of the disc, where the edges matter. RDN0 of one sky is 2-3% below the N0 of the patches at L > 500. The
error of the amplitude of C^kappakappa is 1.27 +- 0.13 of that from `d.cov` for both, and 1.18 +- 0.12 (EB) and 1.13 +- 0.12 (TEB) for the
`"cmb"` filter, as for the uniform depth above.

The square of the mean response leaves out its variation over the area, near the edges: for the same lenses the power of EB is above it by 0.05 +- 0.02,
0.03 +- 0.01 and 0.02 +- 0.01 of the signal in the first three bands. The lenses in `mc_response` have the weights of the estimate. With uniform lenses, the squared response of EB
with the `"cmb"` filter in the first band is 1.03 +- 0.05, where the bands have 0.85 +- 0.04 of the input.

**The kappa-filter and the edges.** The square of the correlation with the lenses for the kappa-filter over that for the `"cmb"` filter
(EB at 5 muK-arcmin, l = 30–1000, 48 simulations) for two sizes of the disc, and from the patches:

| L | 40–70 | 70–100 | 100–200 | 200–400 |
|---|---:|---:|---:|---:|
| Disc of 12 degrees | 0.91 | 1.04 | 1.04 | 1.05 |
| Disc of 24 degrees | 1.02 | 1.11 | 1.09 | 1.08 |
| Patches | 1.14 | 1.12 | 1.08 | 1.03 |

The gain at low L needs an area of many wavelengths, as the kappa-filter gives more weight to the edges.

**On the sphere**, the [survey notebook](../examples/survey.ipynb) has EB to l = 400 on 41% of the sky with 1/f noise and hits that vary by a factor
of 6, and 32 simulations. The mean of the debiased bands is 0.96, 0.99, 1.01, 1.01, 1.01 and 0.97 of the input for the six bands from L = 20 to 300,
with errors of 0.02-0.03. The scatter of the bands, with the noise of an RDN0 from only 32 simulations, is 12, 4, 18, 22, 23 and 25% smaller than for
an isotropic filter that leaves out l < 150. For this the bands are divided by their mean relative to the input; those of
the isotropic filter are not (their mean is 0.88-1.00).

## Other codes

The tests are skipped where the code is not installed (`test_lensitbiases.py` needs `LENSITBIASES` pointing to a
checkout).

| code | compared | agreement |
|---|---|---|
| [plancklens](https://github.com/carronj/plancklens) | temperature source hardening (`ptt_bh_s`): response and N0 | 3e-6 |
| | iterated N0 (`n0s.get_N0_iter`), with the same spectra in the response and `unresolved_E=False` | 1e-4 |
| [tempura](https://github.com/simonsobs/tempura) | normalizations and cross-responses of Hu-Okamoto lensing, curl, amplitude, rotation and source estimators | 1e-5 |
| [falafel](https://github.com/simonsobs/falafel) | estimators on maps | round-off |
| [lensitbiases](https://github.com/NextGenCMB/lensitbiases) | flat-sky response and N1 | `test_lensitbiases.py` |
| [qescov](https://github.com/carronj/qescov) | temperature N1; full-sky Gaussian bispectrum against the flat-sky `T0` | 0.4% (`T0`, sides >= 100) |
| [Cobaya](https://github.com/CobayaSampler/cobaya) 3.6.2 | `test_cobaya` in `test_likelihood.py` compares the log likelihood from exported files with the Python quadratic form for calibration and for a marginalized CMB mean | 1e-10 relative |
| [delensalot](https://github.com/NextGenCMB/delensalot) | MAP estimates on the full sky | [dev/delensalot_comparison.md](../dev/delensalot_comparison.md) |
| [LensIt](https://github.com/carronj/lensit) | flat-sky lensing, Wiener filter and MAP with masks | [dev/lensit_comparison.md](../dev/lensit_comparison.md) |
| CAMB 2.1 | full-sky rotation spectrum from the rotation bispectrum `LensBispectrum.curl` with lenses at single distances, both definitions, with the factors of l + 1/2 of CAMB | 0.05% at L = 3 (0.5% with L(L+1) as in `curl`) |
| Robertson & Lewis (2023) | S/N of the bispectrum of the rotation and two convergences, with their noise curves: 0.4, 1.8 and 1.5 for SO, CMB-S4 and its deep survey, and 0.5, 2.0 and 3.2 with iterative reconstruction | within rounding |
| Fabbian, Lewis & Beck (2019) | N^(3/2) of the cross-spectrum with the true lenses for a CMB-S4-like survey, TT and EB, LSS and post-Born separately | 3-5% at 40 <= L <= 1000 |

## Simulations of the biases

- **N1 on the full sky** (`mc_n1_check.py`), polarization at 1 muK-arcmin and 30 <= l <= 1000, where N1 is 9-29% of N0:
  agreement within the errors of 0.2-0.4% of N1 in ten bands from L = 30 to 1000, also for GMV. The curl estimators
  agree once the pair bias N2 is added (chi^2 = 8.9 for eleven bands, 33 without it).
- **N1 of other estimators** (1 muK-arcmin, 30 <= l <= 500): rotation within errors of 0.2-0.9% of N1, GMV x
  polarization within 0.4-0.6%, and temperature amplitude and sources, whose N1 is below 0.6% of N0, within 1-3e-4 N0.
  Source-hardened GMV on flat boxes to lmax 2000: within errors of 0.7-1.6%.
- **Noise of varying depth**: for the lensing N0 of temperature maps of the full sky with a noise variance `1 + 0.9 cos(theta)`, the
  simulated N0 is 1.090 +- 0.001 of the isotropic one and 1.001 +- 0.001 of that with `depth`. For a simulated ground-based survey (40% of
  the sky, a hits map, 1/f noise, lmax 3000) the isotropic N0 is 2-4% too low, and that with `depth` agrees with the
  Monte Carlo N0 within 0.7% at L > 40, and to 1-2% at lower L.
- **N2**: for the polarization amplitude estimator at 1 muK-arcmin and lmax 500 the simulated bias exceeds N1 by 0.10 N0
  at L < 30, and N1 + N2 reproduces it (chi^2 = 7.6 for six bands, 1370 for N1 alone).
- **N^(3/2)** (`mc_n32_check.py`), lenses of local type, lmax 1000, 1 muK-arcmin GMV: the bias of the cross-spectrum is
  0.998 +- 0.007 of the prediction and the pair term 1.000 +- 0.013.
- **N1 from curl deflections**: 0.995 +- 0.006 of the prediction for EB.
- **Response** (`mc_response_check.py`): the polarization response agrees to 0.05-0.13% at L >= 100, and the L = 1
  responses within errors of 0.5-1%.

## MAP reconstruction

- **The posterior maximum** (`tests/test_iterative_exact.py`): on small flat patches the covariance of the data modes
  for given lenses can be a dense matrix, with the exact determinant and mean field. The data term agrees to round-off,
  and its gradient to 1e-9. The starts from zero, the quadratic estimate and the true lenses reach the same maximum. The
  only approximation is the analytic mean field. Its error moves each mode of the lenses by 0.03 of the posterior
  standard deviation (rms) for EB at 1 muK-arcmin and lmax 1000, 0.05 at lmax 500 and 0.06 for TEB at 0.5 muK-arcmin, on
  patches of 4-9 degrees. (Relative to the estimate that is 0.5-3% at L < 500 and 6-7% at L = 500-1000 for the first,
  where the noise dominates.) The correlation with the input is the same to 0.004 for the first. One simulation of the
  mean field at the same lenses has an error of 0.3-0.45 with `sig_cv`, the least noisy method of `MCMeanField` for
  polarization, so that 40-100 would be needed to do as well, and one used only to correct the response per band does
  not improve on the analytic one either. The error of the analytic mean field hardly matters: with the exact one the
  squared error of the estimate is smaller by less than 1% on average at 1 muK-arcmin, and by 2 +- 1% at 0.5 muK-arcmin
  and lmax 500 (EB patches), with no significant change of the correlation with the input. At the multipoles of real
  surveys it is smaller: for polarization the part from the B modes (to first order in the lenses) is 0.01 of the
  posterior standard deviation at L < 300 for 0.5 muK-arcmin and lmax 4000 (like SPT-3G+), where correcting it changes
  the squared error of the estimate by less than 0.2%, and below 0.002 for surveys like SPT-3G, Advanced SO and LiteBIRD
  (with a 13 arcmin beam). For temperature alone at 0.5 muK-arcmin and lmax 3500, where the response is that of small
  lenses, simulated mean fields are 3-11% larger than the analytic one at L < 300, 0.06-0.15 of the posterior standard
  deviation.
- **The noise** of the normalized estimate at L = 100-1000, from 24 pairs of simulations with the same lenses, relative
  to N0 + N1 of `IterativeLensing`: 0.972 +- 0.008 for EB at 1 muK-arcmin, 0.981 +- 0.011 at 3 muK-arcmin and 0.988 +-
  0.016 for TEB at 5 muK-arcmin (lmax 2000), and 0.94 for EB at 0.5 muK-arcmin and lmax 4000. The model is therefore
  slightly pessimistic for the deepest polarization. For linear lensing with known E modes the noise can be calculated
  exactly, from the inverse curvature matrix averaged over E modes on a small patch. At temperature depths 1 and 0.5
  muK-arcmin (lmax 2000), where N1 is 0.11 and 0.14 N0, N0 + N1 is also 2-3% too high at L = 100-1000, and N0 alone 8-10% too low. The model
  leaves out two effects of the order of N1. N1 increases the residual lenses, and so the residual B modes, but the power
  of these B modes is also lower because the same E modes make them and are used to estimate the lenses. Including all
  pairings with one crossing lowers the prediction from N0 + N1 by 2.3% and 3.6% of N0, bringing the band averages
  within about 1% of the exact noise. `IterativeLensing.noise_correction` has 2.1% and 3.2% for the same lenses (L <= 2000), and 2.4% and 4.0%
  with all lenses, so the predicted noise is 0.98 and 0.965 of N0 + N1. Its change of the residual B modes for given residual lenses agrees to 5% of its largest value
  at all l with a direct sum over wavevectors (EB at 1 muK-arcmin, lmax 600). For TEB at 5 muK-arcmin (lmax 2000) dN is 0.1% of N0. Adding N1 to N0 in the iteration without the
  B-mode correction gives about 6% and 11% too much noise (8% and 16% if the correction is applied to the inverse noise).
- The squared correlation with the input agrees with C^pp / (C^pp + N0 + N1) of `IterativeLensing` to within 0.01 in
  bands above L = 100 for 1 muK-arcmin, 1 arcmin and lmax 3000 on the flat sky, and at 5 muK-arcmin and lmax 1500 on the
  full sky. N1 matters here: without it the prediction is 3-4% high at L > 700 for polarization. At lmax 1000 the model
  is within about 1% at L < 700, and at lmax 500 it is too optimistic above L of about 200.
- The response is within 3% of `IterativeLensing.W` for lmax 2000-3000 (5% in the last band), but not at lower lmax: for
  EB at 1.4 muK-arcmin and lmax 1000 it is about 25% higher at L = 500-700 and 60% higher at L = 700-1000.
  `mp.expected_response()` includes this.
- Debiased spectra from `calibrate_debias` recovered the input within about 2 sigma in every band for flat EB at 1 and 5
  muK-arcmin and lmax 1200, isotropic EB on the sphere and masked flat EB, including bands with N0 up to 80 times the
  signal. Check new configurations on simulations.
- For data with 10% more noise than the simulations, the spectrum with the realization-dependent shift of `calibrate_debias` changes by 0.15-1.1% of
  C + N (rms over bands), and by 0.1-0.2% with coefficients from `rd_sims` of other simulations, where it changes by 3-7% without the shift: see the table in
  [iterative.md](iterative.md#realization-dependent-noise-of-the-map-estimate). For EB on the sphere at lmax 300, and with a mask and varying depth on
  the flat sky at lmax 800 (5 and 3.5 muK-arcmin), the change is 7-17% of N without the shift, and about 0.6% or less in every band with `rd_sims`
  (two and six test simulations), and up to 11% and 3% with coefficients 1.
- For C^phiphi 10% higher than the solver assumes, the MAP spectrum less that of the lenses changes in simulations by 2.4-2.6% of N at L > 200 for EB
  at 3.5 muK-arcmin and lmax 1200 (errors of 0.05-0.15), and 3.7-4.3% at L > 400 at 0.7 muK-arcmin and lmax 2000 (0.07-0.4). `IterativeLensing.noise_derivatives` gives
  2.3-2.5% and 4.3-4.5%. For 1.55 muK-arcmin, a 30 arcmin beam and lmax 1000 these are 4.4-6.3% (0.1-0.2) and 4.7-5.7% at L < 800, and for
  TEB at 6 and 2.2 muK-arcmin and lmax 4000 0.4 +- 0.2% and 0.7%, and 1.1 +- 0.3% and 1.0%, on average for L = 60-2000. With the
  realization-dependent noise and coefficients from the simulations with more noise, 0.1-0.4% is left in the first two cases (0.6-1.3% with coefficients of 1),
  consistent with the N1 matrix times (1 - W)^2 C^phiphi (0.2-0.5%).
- The errors of the lensing amplitude with and without the realization-dependent noise in iterative.md are from flat-sky simulations: for the two
  EB cases 80 of each, with the response from pairs with 10% more lensing or noise for all of them (L = 60-800 and 60-1200; two
  earlier sets of 120-160 gave ratios of 1.30-1.33 and 1.16-1.18, +-0.05-0.10), and for TEB 132-160, with 12-40 pairs (L from 60 to 3000).  All have diagonal weights.
- With a mask and a noise variance that varies by a factor of 9 (32 flat-sky simulations of 12 degrees, EB, effective depth of 3.2 muK-arcmin, lmax 1000, no mean
  field), 10% more noise everywhere changes the spectrum by 8-10% of N, and by 1.2-2.5% with the shift and coefficients of 1 (errors of 0.1-0.4). With an error
  of the noise pattern of 22% (rms) along the variation of the depth, the changes at L = 60-200 and 200-400 are -7.4 and -5.3%, and -5.5 and -3.2% with the shift
  (0.3-0.7), and less than 2% at higher L.
- Two Monte Carlo versions of the realization-dependent noise, from pairs of MAP results and from simulations at the estimated lenses (Legrand & Carron), leave errors
  within 0.4% of C + N (rms over bands) of those of the shift from the spectra with coefficients of 1, for 10% more noise or lensing power in the five cases of the table in
  iterative.md (20 simulations each).
- Runs that continue the MAP estimate of other data differ from runs from the start by up to 0.5% of N for the default `grad_tol`, so differences between
  simulations with the same random numbers should be of runs that start in the same way: the error then cancels to 0.05%.
- The linear mean-field response agrees with the calculation of Legrand & Carron (arXiv:2504.20919), as coded in lenspyx,
  to four digits for temperature with the noise, beams and multipole cuts of that paper. The response of an estimate
  without the mean field, relative to one with it, agrees with `mp.expected_response()` to 0.02 for temperature at 1
  muK-arcmin (lmax 3000) and EB at 5 muK-arcmin (lmax 2000). For EB at 1.4 muK-arcmin and lmax 1000 it is 1.2 at L =
  600-800 where the first-order model gives 1.9, with a warning.
- With `cap=True` the lenses of a patch of 10 degrees radius (lmax 1000, 4 muK-arcmin) agree with those of the full-sky
  calculation to 0.4% rms (3% at L = 2-10), from the lensing of the sky beyond the cap.
