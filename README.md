# hiphi

High-fidelity phi: CMB lensing reconstruction from maps with quadratic and iterative (MAP) estimators, and fast
calculations of their responses and biases, on the full sky and the flat sky. For any estimator that is a sum of
products of filtered maps (lensing and curl from temperature, polarization or both, Hu-Okamoto pairs, amplitude
modulation or patchy tau, polarization rotation, point sources, bias-hardened, shear) it computes

* the true, non-perturbative response, with the lensed gradient spectra and the perpendicular spectra of polarization;
* N0, its realization-dependent version RDN0, and N1 at all L, with the matrix dN1_L / dC^phiphi_L';
* the second-order biases N2 (pair and mean-squared terms) and the N^(3/2) from the bispectrum of the lenses;
* the biases of cross-spectra, of the bispectra of reconstructions, and of a model of iterative reconstruction.

The mean-squared N2 term, the N^(3/2) and the bispectrum biases are not available for sources with a profile, and the last also
not for two different data maps.

`hiphi.iterative` finds the maximum a posteriori (MAP) lenses from full-sky, flat-sky or small-patch maps, with masks,
anisotropic noise, mean fields and debiasing of the power spectrum.

## Install

```bash
pip install .[camb]         # numpy, scipy, ducc0 and camb (used for the CMB spectra unless you give your own)
pip install .[examples]     # with camb, matplotlib and jupyter, for the example notebooks
pip install -e .[test]      # editable, with pytest and camb, to work on the code
```

Python >= 3.11. The C kernels are built at install time, or compiled at first use, so a C compiler is needed at one of the
two: gcc or clang on Linux; gcc on Windows (from mingw-w64); and on macOS gcc (`CC=gcc-14`) rather than Apple clang, with
which they use one thread. Only the Wiener filters of `hiphi.iterative` work without, more slowly. The
install-time build uses `-march=native`; with `HIPHI_NATIVE=0` it uses AVX2 on x86, for installs or wheels to be used
on other CPUs. Where the CPU does not have the instructions of the installed build, the kernels are compiled at first
use instead.

On Windows the `ducc0` wheels have no vector instructions (its vector code is not compiled with MSVC), which makes the
harmonic transforms, and so the full-sky biases, about three times slower. To build it with gcc instead, with gcc on the PATH
(PowerShell):

```powershell
$env:CC = "gcc"; $env:CXX = "g++"; $env:CMAKE_GENERATOR = "Ninja"
$env:DUCC0_FLAGS = "-static -fno-lto -Wa,-muse-unaligned-vector-move"
pip install --no-binary ducc0 --no-cache-dir --force-reinstall --no-deps ducc0
```

[CAMB](https://github.com/cmbant/CAMB) 2.1.1 or later is needed to calculate spectra; without it you can pass your own
(`spec=`). The number of threads is `OMP_NUM_THREADS`, by default all, or `hiphi.set_nthreads(n)`; processes started by
`fork` use one (on macOS use `spawn`, or set `VECLIB_MAXIMUM_THREADS=1`: its linear algebra can hang after a fork).

## Quick start

```python
import hiphi

exp = hiphi.Experiment(delta_T=6.0, fwhm=1.4, lmin=30, lmax_T=3000, lmax_P=3000)   # muK-arcmin, arcmin
rec = hiphi.Reconstruction(exp, "TEB", Lmax=3000)  # GMV lensing; CAMB spectra are computed (and cached) if none given
R = rec.response()                        # true response, including the perpendicular spectra
N0, N1 = rec.N0(), rec.N1()               # kappa normalization (norm="phi" for phi), L = 0..Lmax
N2 = rec.N2([100, 300, 1000])             # flat-sky N2 at chosen L

pol = hiphi.Reconstruction(exp, "EB", Lmax=3000, spec=rec.spec)
x = rec.cross(pol)                        # GMV x polarization: x.N0(), x.N1(), x.N2(Ls)
```

The full-sky N1 at all L <= 3000 takes about 20 s, 50 s and 1.6 minutes for T, polarization and GMV on three threads, and
`rec.N1(flat=True)` about half of that with the same output.

A MAP reconstruction of a simulated patch (`run` takes 7 s on four cores; `normalized` calculates a model of the
response):

```python
import numpy as np
from hiphi.iterative import MAPLensing

deep = hiphi.Experiment(delta_T=1.0, fwhm=1.0, lmin=30, lmax_T=3000, lmax_P=3000)
mp = MAPLensing(deep, "EB", sky="flat", n=512, box=np.radians(15.0))
data, phi_in = mp.simulate(rng=1)
res = mp.run(*data, n_iter=8)
kappa_hat = res.normalized()              # approximately unit response
L, rho = mp.correlation(res.phi[-1], phi_in, edges=np.arange(100, 3001, 100))
```

## Documentation

| | page | example notebook |
|---|---|---|
| Surveys, spectra, response, N0, N1, N2, N^(3/2), derivatives, likelihoods, model of iterative reconstruction | [docs/biases.md](https://github.com/cmbant/hiphi/blob/main/docs/biases.md) | [biases](https://github.com/cmbant/hiphi/blob/main/examples/biases.ipynb) |
| Other fields, Hu-Okamoto pairs, bias hardening, different maps for the legs, shear, your own estimator | [docs/estimators.md](https://github.com/cmbant/hiphi/blob/main/docs/estimators.md) | [estimators](https://github.com/cmbant/hiphi/blob/main/examples/estimators.ipynb) |
| Estimators on maps, RDN0, Monte Carlo N1, data splits, mean fields, masks and uneven depth | [docs/simulations.md](https://github.com/cmbant/hiphi/blob/main/docs/simulations.md) | [simulations](https://github.com/cmbant/hiphi/blob/main/examples/simulations.ipynb) |
| Bispectra of reconstructions and tracers | [docs/bispectra.md](https://github.com/cmbant/hiphi/blob/main/docs/bispectra.md) | [bispectra](https://github.com/cmbant/hiphi/blob/main/examples/bispectra.ipynb) |
| Iterative (MAP) reconstruction and its debiasing | [docs/iterative.md](https://github.com/cmbant/hiphi/blob/main/docs/iterative.md) | [iterative](https://github.com/cmbant/hiphi/blob/main/examples/iterative.ipynb) |
| Masks, anisotropic noise, small patches | [docs/iterative.md](https://github.com/cmbant/hiphi/blob/main/docs/iterative.md#masks-and-anisotropic-noise) | [masks and patches](https://github.com/cmbant/hiphi/blob/main/examples/masks_and_patches.ipynb), [a survey](https://github.com/cmbant/hiphi/blob/main/examples/survey.ipynb) |
| Wiener filter methods and preconditioners, with timings | [docs/wiener_filter.md](https://github.com/cmbant/hiphi/blob/main/docs/wiener_filter.md) | |
| Accuracy: comparisons with simulations and other codes | [docs/validation.md](https://github.com/cmbant/hiphi/blob/main/docs/validation.md) | |
| Papers to cite | [docs/references.md](https://github.com/cmbant/hiphi/blob/main/docs/references.md) | |

The docstrings have the full lists of arguments. Notes on the development of the masked Wiener filters are in `dev/`.

## Modules

| module | contents |
|---|---|
| `reconstruction` | high level: `Reconstruction`, `CrossReconstruction` (`rec.cross(other)`), `IterativeLensing`, `cmb_derivatives`, `lensing_derivatives` |
| `likelihood` | `rec.likelihood_data(edges, fsky=...)`: windows, biases, linear corrections and covariance (Gaussian, or from simulations) of a lensing power spectrum, and a dataset for Cobaya |
| `patches` | `PatchReconstruction`: normalization, N0, N1, variance and likelihood for uneven depth and a mask |
| `tracers` | `LensingTracers`: other tracers of the lenses, for the iterative estimators |
| `spectra` | `Experiment`, `camb_spectra`, `CambLensing` (partially delensed spectra), `matrices` (observed, response and perpendicular TEB matrices) |
| `estimators`, `moments` | `Leg`, `Term`, `Estimator`: general separable estimators; `quadratic`, `lensing`, `squeezed`, `Profile`, `inverse_filter`; shear and dilation from angular moments |
| `hybrid`, `fullsky` | `LensingBiases`: full-sky N1 at all L; `FullSkyBiases`: full-sky response, N0, N1 |
| `flatsky` | `FlatSkyBiases` (response, N0, RDN0, N1), `FlatN2`, `FlatN32`, `FlatKernels` (bispectrum kernels, N2_M), and estimators on a periodic box |
| `lens_bispectrum` | `LensBispectrum`: non-linear structure and post-Born lensing, and the bispectrum of the field rotation |
| `maps` | estimators on the sphere, simulations, RDN0, Monte Carlo N1, splits; `CapGrid`, `CapTransform`, `rotate_alm` for small patches |
| `iterative` | `MAPLensing`, `QuadraticLensing` (quadratic estimates from maps of uneven depth, and their debiased spectra), lensing operators, pixel noise models, Wiener filters, mean fields, debiasing |
| `wigner` | one-dimensional Wigner transforms |

## Tests

Conventions for working on the code are in `AGENTS.md`; `pre-commit install` checks each commit with ruff.

`pytest -m "not slow and not medium"` runs the fast checks, as the continuous integration does (a few minutes);
`pytest -m "not slow"` adds longer ones, and `pytest` the slow ones. Comparisons with other codes
are skipped where these are not installed; see [docs/validation.md](https://github.com/cmbant/hiphi/blob/main/docs/validation.md).

The spherical harmonic and non-uniform transforms are those of [ducc0](https://gitlab.mpcdf.mpg.de/mtr/ducc), and the
spectra come from [CAMB](https://camb.info). Please cite the
[papers](https://github.com/cmbant/hiphi/blob/main/docs/references.md) behind the parts you use, as well as this
package.

## Licence

Copyright 2026 Antony Lewis. hiphi is free software, under the GNU Lesser General Public License, version 3 or later
([COPYING.LESSER](https://github.com/cmbant/hiphi/blob/main/COPYING.LESSER), which adds to the GNU General Public License in
[COPYING](https://github.com/cmbant/hiphi/blob/main/COPYING)). Its dependency ducc0 is under the GNU General Public License,
version 2 or later.
