# qebias

Fast biases of CMB quadratic estimators with general separable weights, on the full sky and the flat sky:

* the response R_L, the Gaussian bias N0 and the first-order bias N1 (with the N1 matrix dN1_L / dC^phiphi_L'),
  for lensing and curl estimators from temperature, polarization or both (GMV), cross spectra of two estimators,
  and any other estimator that is a sum of products of filtered spin-weighted maps;
* the second-order pair bias N2 (flat sky): the ring of two second-order links whose lens legs are contracted with
  each other;
* the true (non-perturbative) response of any estimator, with the lensed gradient spectra and the perpendicular
  gradient spectra of polarization (Lewis, Challinor & Hanson 2011), flat-sky or full-sky (CAMB >= 2.0.6), so that
  estimators are normalized by their actual response rather than by 1/N0.

The full-sky N1 at all L costs about as much as a flat-sky calculation: the two estimator points are integrated over
their separation, the lens position over the sphere (truncated where that is harmless), with exact rows from
one-dimensional Wigner transforms at low L. The method and its accuracy are described in the note
`lensing_bispectrum/fullsky_biases.tex` of the repository this package lives in.

## Install

```bash
pip install -e .            # numpy, scipy, ducc0; builds the OpenMP kernel (or compiles it at first use)
pip install -e .[test]      # with pytest and camb
```

## Quick start

```python
import qebias as qb

exp = qb.Experiment(delta_T=6.0, fwhm=1.4, lmin=30, lmax_T=3000, lmax_P=3000)
rec = qb.Reconstruction(exp, "TEB")       # GMV lensing; CAMB spectra are computed (and cached) when none are given
R = rec.response()                        # true response, including the perpendicular spectra
N0, N1 = rec.N0(), rec.N1()               # kappa normalization (norm="phi" for phi), L = 0..Lmax
N2 = rec.N2([100, 300, 1000])             # flat-sky N2 at chosen L
```

With lmax = 3000 the full-sky N1 at all L takes a few minutes (Table II of the note) and N2 at two multipoles
7, 28 and 53 s for T, polarization and GMV (default nq=(32, 16), dl=30; machine shared, a few threads).

`Reconstruction(exp, fields, curl=False, spec=None, perp=True, weights="grad", perp_weights=False, est=None)`:
`spec` is a dict of spectra as returned by `spectra.camb_spectra` (or None for CAMB); the weights use the lensed
gradient spectra (`"unl"`, `"len"` for unlensed or lensed); `perp_weights=True` also puts the perpendicular spectra
in the weights (then N0 = 1/R again); `est` takes any `Estimator` instead.

## Lower level

```python
import numpy as np
import qebias as qb

spec = qb.spectra.camb_spectra(4000)                 # needs camb; or supply your own spectra
exp = qb.spectra.Experiment(delta_T=6.0, fwhm=1.4, lmin=30, lmax_T=3000, lmax_P=3000)
lmax = exp.lmax
NT, NP = exp.noise(lmax)
Ctot, Cg = qb.spectra.matrices(spec, lmax, NT, NP)    # observed and (lensed-gradient) response TEB matrices
F = qb.inverse_filter(Ctot, exp.lmin, exp.lmax_T, exp.lmax_P, joint=True)
gmv = qb.lensing(lmax, Cg, F, "TEB")                  # GMV lensing estimator; curl=True for the curl estimator

lb = qb.LensingBiases(gmv, gmv, Ctot, Cg)
R = lb.response().real
N0 = lb.N0u().real / R ** 2
n1u, dn1 = lb.N1u(spec["pp"][:2 * lmax + 1], matrix=True)
N1 = n1u.real / R ** 2                                # phi normalization; times (L(L+1))^2/4 for kappa
```

All bias methods return unnormalized quantities: for estimators x and y the bias of the normalized cross spectrum is
N_L / (R^x_L conj(R^y_L)).

## Modules

| module | contents |
|---|---|
| `estimators` | `Leg`, `Term`, `Estimator`: general separable estimators; `lensing()` (lensing or curl, T / EB / TEB), `inverse_filter()`, `teb_matrix()` |
| `spectra` | white noise, `Experiment`, `matrices()` (observed, response and perpendicular TEB matrices), `camb_spectra()` (lensed, gradient and perpendicular spectra; full-sky gradient spectra with CAMB >= 2.0.6) |
| `fullsky.FullSkyBiases` | full-sky response, N0, N1: `N1u` (two-centre method with truncations), `N1u_lowL` (exact rows), `N1u_exact` (validation) |
| `flatsky.FlatSkyBiases` | flat-sky response, N0 and N1 (with the matrix) at chosen L |
| `flatsky.n2.FlatN2` | flat-sky N2 pair bias for any pair of estimators |
| `reconstruction.Reconstruction` | high level: estimator for an `Experiment`, true response, normalized N0, N1, N2; CAMB when no spectra are given |
| `hybrid.LensingBiases` | driver: full-sky N1 at all L with the default truncations and exact low-L rows; flat-sky N1 interpolated in L |
| `maps` | map-level evaluation of an estimator (`qe_alm`), for simulations |
| `wigner` | one-dimensional Wigner transforms with ducc0 (`wig`, `wigc` and packed batches) |

## Tests

`pytest -m "not slow"` runs the quick checks (a few minutes); `pytest` adds the slow ones. The dense reference
(`tests/test_dense.py`) compares the response, N0 and N1 with brute-force linear algebra at low lmax for lensing,
curl and random general estimators; `tests/test_qescov.py` compares temperature N1 with qescov when it is installed;
`tests/test_plancklens.py` compares the full-sky responses (T, polarization, GMV lensing and curl) with plancklens
(agreement to 1e-8 above L = 30) and `tests/test_lensitbiases.py` the flat-sky response and N1 with lensitbiases, when
those are installed; `tests/test_perp.py` checks the perpendicular spectra in the response and N1 (full sky against flat sky, and the flat
sky against the independent, simulation-checked code of `lensing_bispectrum/code/qe.py`).
