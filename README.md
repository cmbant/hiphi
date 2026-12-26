# hiphi

High-fidelity phi: CMB lensing reconstruction from maps with quadratic and iterative (MAP) estimators, and fast
calculations of their responses and biases, on the full sky and the flat sky. For any estimator that is a sum of
products of filtered maps (lensing and curl from temperature, polarization or both, Hu-Okamoto pairs, amplitude
modulation or patchy tau, polarization rotation, point sources, bias-hardened, shear) it computes

* the true, non-perturbative response, with the lensed gradient spectra and the perpendicular spectra of polarization;
* N0, its realization-dependent version RDN0, and N1 at all L, with the matrix dN1_L / dC^phiphi_L';
* the second-order biases N2 (pair and mean-squared terms) and the N^(3/2) from the bispectrum of the lenses;
* the biases of cross-spectra, of the bispectra of reconstructions, and of a model of iterative reconstruction.

`hiphi.iterative` finds the maximum a posteriori (MAP) lenses from full-sky, flat-sky or small-patch maps, with masks,
anisotropic noise, mean fields and debiasing of the power spectrum.

## Install

```bash
pip install -e .[camb]      # numpy, scipy, ducc0 and camb (used for the CMB spectra unless you give your own)
pip install -e .[examples]  # with camb, matplotlib and jupyter, for the example notebooks
pip install -e .[test]      # with pytest and camb
```

Python >= 3.10. The C kernels are built at install time, or compiled at first use, so a C compiler (gcc or clang) is
needed at one of the two (tested on Linux). Only the Wiener filters of `hiphi.iterative` work without, more slowly. The
install-time build uses `-march=native`; with `HIPHI_NATIVE=0` it uses AVX2 on x86, for installs or wheels to be used
on other CPUs. Where the CPU does not have the instructions of the installed build, the kernels are compiled at first
use instead.

The full-sky gradient spectra and the exact second-order response of N2 need CAMB 2.0.6 ([PR
238](https://github.com/cmbant/CAMB/pull/238)), which may not yet be on PyPI. With an older CAMB the flat-sky gradient
spectra are used, and N2 and N^(3/2) use the lensed gradient spectra for the second-order response. The number of threads
is `OMP_NUM_THREADS`, by default all, or `hiphi.set_nthreads(n)`; processes started by `fork` use one.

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

A MAP reconstruction of a simulated patch (`run` takes 7 s on four cores; `normalized` calculates a model of the response,
which takes several times longer with CAMB before 2.0.6):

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
| Surveys, spectra, response, N0, N1, N2, N^(3/2), derivatives, model of iterative reconstruction | [docs/biases.md](https://github.com/cmbant/CosmologyProjects/blob/master/hiphi/docs/biases.md) | [biases](https://github.com/cmbant/CosmologyProjects/blob/master/hiphi/examples/biases.ipynb) |
| Other fields, Hu-Okamoto pairs, bias hardening, different maps for the legs, shear, your own estimator | [docs/estimators.md](https://github.com/cmbant/CosmologyProjects/blob/master/hiphi/docs/estimators.md) | [estimators](https://github.com/cmbant/CosmologyProjects/blob/master/hiphi/examples/estimators.ipynb) |
| Estimators on maps, RDN0, Monte Carlo N1, data splits, mean fields | [docs/simulations.md](https://github.com/cmbant/CosmologyProjects/blob/master/hiphi/docs/simulations.md) | [simulations](https://github.com/cmbant/CosmologyProjects/blob/master/hiphi/examples/simulations.ipynb) |
| Bispectra of reconstructions and tracers | [docs/bispectra.md](https://github.com/cmbant/CosmologyProjects/blob/master/hiphi/docs/bispectra.md) | [bispectra](https://github.com/cmbant/CosmologyProjects/blob/master/hiphi/examples/bispectra.ipynb) |
| Iterative (MAP) reconstruction and its debiasing | [docs/iterative.md](https://github.com/cmbant/CosmologyProjects/blob/master/hiphi/docs/iterative.md) | [iterative](https://github.com/cmbant/CosmologyProjects/blob/master/hiphi/examples/iterative.ipynb) |
| Masks, anisotropic noise, small patches | [docs/iterative.md](https://github.com/cmbant/CosmologyProjects/blob/master/hiphi/docs/iterative.md#masks-and-anisotropic-noise) | [masks and patches](https://github.com/cmbant/CosmologyProjects/blob/master/hiphi/examples/masks_and_patches.ipynb) |
| Wiener filter methods and preconditioners, with timings | [docs/wiener_filter.md](https://github.com/cmbant/CosmologyProjects/blob/master/hiphi/docs/wiener_filter.md) | |
| Accuracy: comparisons with simulations and other codes | [docs/validation.md](https://github.com/cmbant/CosmologyProjects/blob/master/hiphi/docs/validation.md) | |
| Papers to cite | [docs/references.md](https://github.com/cmbant/CosmologyProjects/blob/master/hiphi/docs/references.md) | |

The docstrings have the full lists of arguments. Notes on the development of the masked Wiener filters are in `dev/`.

## Modules

| module | contents |
|---|---|
| `reconstruction` | high level: `Reconstruction`, `CrossReconstruction` (`rec.cross(other)`), `IterativeLensing`, `cmb_derivatives`, `lensing_derivatives` |
| `spectra` | `Experiment`, `camb_spectra`, `CambLensing` (partially delensed spectra), `matrices` (observed, response and perpendicular TEB matrices) |
| `estimators`, `moments` | `Leg`, `Term`, `Estimator`: general separable estimators; `quadratic`, `lensing`, `squeezed`, `Profile`, `inverse_filter`; shear and dilation from angular moments |
| `hybrid`, `fullsky` | `LensingBiases`: full-sky N1 at all L; `FullSkyBiases`: full-sky response, N0, N1 |
| `flatsky` | `FlatSkyBiases` (response, N0, RDN0, N1), `FlatN2`, `FlatN32`, `FlatKernels` (bispectrum kernels, N2_M), and estimators on a periodic box |
| `lens_bispectrum` | `LensBispectrum`: non-linear structure and post-Born lensing |
| `maps` | estimators on the sphere, simulations, RDN0, Monte Carlo N1, splits; `CapGrid`, `CapTransform`, `rotate_alm` for small patches |
| `iterative` | `MAPLensing`, lensing operators, pixel noise models, Wiener filters, mean fields, debiasing |
| `wigner` | one-dimensional Wigner transforms |

## Tests

`pytest -m "not slow"` runs the quick checks (a few minutes); `pytest` adds the slow ones. Comparisons with other codes
are skipped where these are not installed; see [docs/validation.md](https://github.com/cmbant/CosmologyProjects/blob/master/hiphi/docs/validation.md).

The spherical harmonic and non-uniform transforms are those of [ducc0](https://gitlab.mpcdf.mpg.de/mtr/ducc), and the
spectra come from [CAMB](https://camb.info). Please cite the [papers](https://github.com/cmbant/CosmologyProjects/blob/master/hiphi/docs/references.md) behind the parts you use, as
well as this package.
