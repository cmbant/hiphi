# Estimators

Almost everything in [biases](biases.md) and [simulations](simulations.md) works in the same way for all of these (not the
mean-squared N2 term and what uses its kernels, for sources with a profile, and the bispectrum kernels for two data maps).

## Other fields

`Reconstruction(exp, fields, field=...)` takes one of `hiphi.FIELDS`:

| `field` | distortion |
|---|---|
| `"lens"` (default), `"curl"` | gradient and curl lensing (`curl=True` is the same as `"curl"`) |
| `"amp"` | amplitude modulation, delta X = x X for T and Q +- iU |
| `"tau"` | patchy screening, X -> exp(-tau) X (the opposite response to `"amp"`) |
| `"rot"` | rotation, Q + iU -> exp(2 i alpha)(Q + iU), alpha in radians |
| `"src"` | unresolved point sources, delta <T(n) T(n')> = S(n) delta(n, n'), temperature only, S in muK^2 sr |

The curl potential Omega is that of the deflection `grad phi + (-d_y Omega, d_x Omega)`, as in healpy and lenspyx; some
papers use the opposite sign (see [bispectra.md](bispectra.md#bispectrum-of-the-field-rotation)).

```python
tau = hiphi.Reconstruction(exp, "TEB", field="tau", spec=rec.spec)
N0_tau, N1_tau = tau.N0(), tau.N1()        # norm applies only to lensing and curl: tau is not rescaled
rot = hiphi.Reconstruction(exp, field="rot", pairs="EB", spec=rec.spec)
R_src = rec.response("src")                # point-source response of the lensing estimator
```

The weights use the lensed spectra, and the estimators are normalized by their linear response to the field, which is
all that is needed for a field that vanishes under the null hypothesis. Their N1, N2 and N2_M are those from lensing.
`rec.primary_lensing()` is the lensing bias
|R^phi/R|^2 C^phiphi of a non-lensing estimator that adds to its N1 (`rec.cross(other).primary_lensing()` for a cross-spectrum, e.g. tau x phi).

**Amplitude and tau estimators with BB pairs.** The lensing B modes are of first order in the lenses, so when the
observed B modes are mostly lensing, N2 and N2_M of these estimators are comparable to N1. `rec.N1()` warns when more
than 30% of the B power in the band is lensing: add `rec.N2` and `rec.N2_M`, or leave the BB pair out with `pairs=`
(e.g. `"TT,TE,EE,EB,TB"`, with `joint=True` for the joint filter). Lensing estimators, also those hardened against
`"amp"`, are not affected.

## Hu-Okamoto pairs

`pairs="TT,TE,EE,EB,TB"` (any subset) builds the estimators from separately filtered fields, each pair XY taking both
orderings. These are the conventional separable approximations (TE in particular is not the optimal TE-only estimator),
so N0 and the response differ, and the normalized N0 is N0u / R^2. Without `pairs` the estimator is the global
minimum-variance (GMV) one of the `fields`, with the joint inverse-covariance filter.

## Bias hardening and crosses

`rec.hardened("src")` (or `("src", "amp")`, any fields) subtracts the quadratic estimators of those fields with the same
filter, weighted per L so that the response to each of them vanishes (Namikawa, Hanson & Takahashi 2013). It is a
`Reconstruction` like any other.

Sources with a common shape are hardened against with a profile, `rec.hardened(hiphi.Profile(u_l))`: the source field adds
`u_l1 u_l2` times itself to the covariance of the temperature multipoles `l1`, `l2` (Sailer, Schaan & Ferraro 2020). A
beam-deconvolved point source has `u_l = 1`; for clusters `u_l` is, for example, the square root of their power
spectrum. `Reconstruction(exp, "T", field=hiphi.Profile(u_l))` is the estimator of the source field itself.

`x = rec.cross(other)` accepts estimators of any fields and with different lmax; their responses are `x.a.response()` and
`x.b.response()`.

## Different maps for the two legs

```python
cut = hiphi.Experiment(delta_T=6.0, fwhm=1.4, lmin=30, lmax_T=2000, lmax_P=3000)
rec2 = hiphi.Reconstruction(exp, "T", spec=rec.spec, exp_grad=cut, symmetrize="optimal")  # gradient leg to l = 2000
splits = rec.cross(rec, noise_cross=0)                                       # two maps with independent noise
```

`exp_grad` makes the gradient leg from a second map with its own noise, cuts and filter, e.g. one cleaned of
foregrounds. On its own this estimator is very noisy at low L: with these cuts the temperature N0 at L = 5 is 120 times
that without the lower cut. `symmetrize=True` takes the mean with the maps exchanged (3.3 times), but is up to 10%
noisier than the single estimator at high L. `symmetrize="optimal"` combines the two with the weights at each L that
give the smallest N0, and is never noisier than either. `noise_cross` is the noise that the maps have in common: `None`
for the same map with other cuts, `0` for independent noise, or cross-spectra `(N_T, N_P)`. The functions on maps then
take a tuple of maps for each field (`qe_alm(rec, (t1, t2), (e1, e2), (b1, b2))`).

## Shear and dilation

These use a part of the angular dependence of the temperature weights, which can be less sensitive to foregrounds. There
are two kinds.

- `Reconstruction(exp, "T", weights="shear")` or `"dilation"`: the angular moments m = 2 and 0 of the full-sky weights
  at fixed `l1 + l2`, orthogonal on the sphere (Carron & Lewis 2024) apart from the effect of the band limits at L near
  lmax. They are sums of 21 (shear) or 17 (dilation) separable terms, with no approximation in the angular dependence.
  The best dependence on `l1 + l2` is approximated, at a cost of about 10% or less in variance for `L <= lmax / 2`
  (`rec.est.efficiency`; `weights_kw=dict(basis="full")` is closer to optimal, and slower).
  `weights_kw=dict(sources="src")` (or a `Profile`) gives shear weights without response to these sources at each `l1 +
  l2`. At low L this is much less sensitive to errors in the assumed profile than `Reconstruction(exp, "T",
  weights="shear").hardened("src")`, which cancels only the total response but often has a lower noise. Use `lmin` of
  about 30 or more.
- `weights="squeezed-shear"` or `"squeezed-dilation"`: approximate weights, from the flat-sky limit where the lens
  multipole L is much smaller than the CMB multipoles (Schaan & Ferraro 2019; Qu, Challinor & Sherwin 2023 for the shear
  on the full sky). They are still applied to full-sky maps, and their response, N0 and N1 are computed without this
  approximation. They use the lensed spectrum in the weights, as in these papers, where the others use the gradient
  spectrum. They have 2 terms and 1, so they are faster, and at low L their noise is similar. At higher L the
  shear is not exactly orthogonal to isotropic signals, and the noise of both is infinite where the response goes through
  zero.

## Separate cuts for E and B

`Experiment` has one range of multipoles for E and B. For other cuts with isotropic noise, set the filter to zero for data
that are not used, or for a MAP reconstruction the inverse noise. For example, with B modes only at `200 <= l <= 1000`:

```python
import numpy as np, hiphi
from hiphi.iterative import FlatLensingOp, IsotropicNoise, MAPLensing

exp = hiphi.Experiment(delta_T=3, fwhm=1.4, lmin=30, lmax_T=1500, lmax_P=1500)
spec = hiphi.spectra.camb_spectra(3500)
l = np.arange(1501)
useB = (l >= 200) & (l <= 1000)

rec = hiphi.Reconstruction(exp, "EB", spec=spec, Lmax=500)
F = rec.est.F.copy()
F[~useB, 2, 2] = 0
cut = hiphi.Reconstruction(exp, "EB", spec=spec, Lmax=500, est=hiphi.lensing(rec.lmax, rec.Cresp, F, "EB", Lmax=500))
N0, N1 = cut.N0(), cut.N1()

NP = exp.noise()[1]
Ninv = np.zeros((1501, 3, 3))
Ninv[:, 1, 1] = np.where(l >= 30, 1 / NP, 0)
Ninv[:, 2, 2] = np.where(useB, 1 / NP, 0)
n, box = 192, np.radians(15.0)
op = FlatLensingOp(n, box, lmax_dat=1500, lmax_unl=2000, band=5000)                  # CurvedLensingOp for the full sky
mp = MAPLensing(noise=IsotropicNoise(op, Ninv, fields="EB"), spec=spec, Lmax=1500, sky="flat", n=n, box=box)
```

In a joint filter with temperature (`TEB`), a cut of E also changes the filter of T: calculate `F` again there from the total
spectra without E. The inverse noise can also have a different noise for E and B. For the quadratic estimator that changes the
total spectra as well as the filter, so use the [lower-level classes](biases.md#lower-level) with your own `Ctot`.

This does not carry over to masked maps, where E and B are not separate: the noise models for pixels have weights for Q and
U. A cut of B modes there needs a noise covariance that is not diagonal in pixels, which is not implemented. For quadratic
estimators, E and B maps that were separated before can be used with any cuts, with the effect of the mask from simulations.

## Your own estimator

Any other separable estimator is a sum of products of two filtered maps ("legs", see `hiphi/estimators.py`), and is
used through `est=` of `Reconstruction` or the [lower-level classes](biases.md#lower-level). For example, continuing
from the code there, an estimator of sources with a Gaussian profile from temperature, and its response to lensing:

```python
l = np.arange(lmax + 1)
u = np.exp(-l * (l + 1) * np.radians(2 / 60) ** 2 / (16 * np.log(2)))   # profile of FWHM 2 arcmin
F_T = hiphi.inverse_filter(Ctot, exp.lmin, exp.lmax_T, 0)               # temperature only
leg = hiphi.Leg(0, {0: u})                                              # spin 0, u_l times the filtered T
prof = hiphi.Estimator([hiphi.Term(leg, leg, 0.5 * np.ones(2 * lmax + 1))], F_T)
pb = hiphi.FullSkyBiases(prof, prof, Ctot, Cg, Cperp=Cp)
N0u, R_lens = pb.N0u().real, pb.response(field="lens").real
```
