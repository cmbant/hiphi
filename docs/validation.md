# Accuracy: simulations and other codes

What the results were compared with, and how well they agree. Most of these are in `tests/`.

## Exact calculations

- `test_dense.py`: response, N0 and N1 against brute-force linear algebra at low lmax, for lensing, curl and random
  general estimators; `test_fields.py`: the same for the other fields and Hu-Okamoto pairs.
- `test_perp.py`: the perpendicular spectra in the response and N1, full sky against flat sky and against a direct
  Wigner-3j evaluation.
- `test_flat_twocentre.py`: flat-sky N1 at all L against the calculation for each multipole.
- `test_n32.py`: the N^(3/2) pair term against lattice sums.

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
  muK-arcmin (lmax 2000), where N1 is 0.11 and 0.14 N0, N0 + N1 is also 2-3% too high at L = 100-1000. The model
  leaves out two effects of the order of N1. N1 increases the residual lenses, and so the residual B modes, but the power
  of these B modes is also lower because the same E modes make them and are used to estimate the lenses. Including all
  pairings with one crossing lowers the prediction from N0 + N1 by 2.3% and 3.6% of N0, bringing the band averages
  within about 1% of the exact noise. Iterating the lens correction alone gives about 8% and 16% too much noise.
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
- The linear mean-field response agrees with the calculation of Legrand & Carron (arXiv:2504.20919), as coded in lenspyx,
  to four digits for temperature with the noise, beams and multipole cuts of that paper. The response of an estimate
  without the mean field, relative to one with it, agrees with `mp.expected_response()` to 0.02 for temperature at 1
  muK-arcmin (lmax 3000) and EB at 5 muK-arcmin (lmax 2000). For EB at 1.4 muK-arcmin and lmax 1000 it is 1.2 at L =
  600-800 where the first-order model gives 1.9, with a warning.
- With `cap=True` the lenses of a patch of 10 degrees radius (lmax 1000, 4 muK-arcmin) agree with those of the full-sky
  calculation to 0.4% rms (3% at L = 2-10), from the lensing of the sky beyond the cap.
