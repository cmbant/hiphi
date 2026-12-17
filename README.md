# qebias

Fast biases of CMB quadratic estimators with general separable weights, on the full sky and the flat sky:

* the response R_L, the Gaussian bias N0 and the first-order bias N1 (with the N1 matrix dN1_L / dC^phiphi_L'),
  for lensing and curl estimators from temperature, polarization or both (GMV), cross spectra of two estimators,
  and any other estimator that is a sum of products of filtered spin-weighted maps;
* the second-order pair bias N2 (flat sky): the ring of two second-order links whose lens legs are contracted with
  each other.

The full-sky N1 at all L costs about as much as a flat-sky calculation: the two estimator points are integrated over
their separation, the lens position over the sphere (truncated where that is harmless), with exact rows from
one-dimensional Wigner transforms at low L. The method and its accuracy are described in the note
`lensing_bispectrum/fullsky_biases.tex` of the repository this package lives in.

## Install

```bash
pip install -e .            # numpy, scipy, ducc0; builds the OpenMP kernel (or compiles it at first use)
pip install -e .[test]      # with pytest and camb
```

## Example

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
| `spectra` | white noise, `Experiment`, `matrices()` (observed and response TEB matrices), `camb_spectra()` |
| `fullsky.FullSkyBiases` | full-sky response, N0, N1: `N1u` (two-centre method with truncations), `N1u_lowL` (exact rows), `N1u_exact` (validation) |
| `flatsky.FlatSkyBiases` | flat-sky response, N0 and N1 (with the matrix) at chosen L |
| `flatsky.n2.FlatN2` | flat-sky N2 pair bias for any pair of estimators |
| `hybrid.LensingBiases` | driver: full-sky N1 at all L with the default truncations and exact low-L rows; flat-sky N1 interpolated in L |
| `maps` | map-level evaluation of an estimator (`qe_alm`), for simulations |
| `wigner` | one-dimensional Wigner transforms with ducc0 (`wig`, `wigc` and packed batches) |

## Tests

`pytest -m "not slow"` runs the quick checks (a few minutes); `pytest` adds the slow ones. The dense reference
(`tests/test_dense.py`) compares the response, N0 and N1 with brute-force linear algebra at low lmax for lensing,
curl and random general estimators; `tests/test_qescov.py` compares temperature N1 with qescov when it is installed.
