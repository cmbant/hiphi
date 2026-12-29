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

- `hiphi.cmb_derivatives(rec, edges)`: derivatives of ln R^2 (the response squared, as it enters the power spectrum) and of
  N1 with respect to the CMB spectra in bands of `l(l+1) C_l / 2 pi`, for a fixed estimator and normalization, to
  marginalize over the CMB spectra in a lensing likelihood. `n1=False` is much faster.
- `hiphi.lensing_derivatives(rec, edges, camb)`: total derivatives of ln R^2 and N1 with respect to ln C^phiphi in bands of
  the lens multipole, for `camb` a `hiphi.CambLensing` with the model of the spectra. Unlike `rec.N1(matrix=True)` they
  include the change of the lensed gradient spectra.
- `Reconstruction(exp, est=rec.est, spec=other)`: the biases of the same estimator for a sky with other spectra.

## Model of iterative reconstruction

`hiphi.IterativeLensing(exp, fields, n_iter=4)` is the usual analytic model of iterative (MAP) reconstruction. Each step
rebuilds the estimator, filter and true response from the CMB lensed only by the residual C^phiphi (1 - W), with W =
C^phiphi / (C^phiphi + N0) of the previous step, and the lensing B modes from E modes that the survey does not measure,
which cannot be removed (`unresolved_E=False` leaves them out: N0 is then 12-17% too low for EB at 1.4 muK-arcmin and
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
There is no N^(3/2) or bispectrum of the lenses for this model (`N32`, `bispectrum` are of a `Reconstruction`).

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
