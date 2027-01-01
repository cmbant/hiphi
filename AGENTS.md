# hiphi

Python package (C kernels through ctypes, transforms from ducc0) for CMB lensing reconstruction: quadratic and iterative
estimators, their responses and biases, on the full and flat sky. The docstring of `src/hiphi/__init__.py` is the map of
the modules, `docs/` the user guides, `examples/` the notebooks and `dev/` notes and comparisons that are not tests.

## Setup and checks

```bash
pip install -e .[test] pre-commit     # needs CAMB >= 2.1.1 and a C compiler
pre-commit install                    # lint on each commit (only in the repository of hiphi alone)
pre-commit run --files $(git ls-files)
OMP_NUM_THREADS=1 pytest -n auto -m "not slow and not medium"     # as the CI, a few minutes
```

- Do not use `pre-commit run --all-files`: where this is a directory of a larger repository, it also changes the files outside it.
- After changing code, also run the `medium` and `slow` tests of the part changed (`pytest tests/test_n32.py`).
- An edited `.c` file is recompiled at the next import, into `~/.cache/hiphi` (`HIPHI_CACHE`); `pip install -e .` rebuilds it.
- The CI (`.github/workflows/tests.yml`) runs the lint and the fast tests on the oldest and latest Python.
- `.github/workflows/wheels.yml` builds the wheels for Linux, macOS and Windows and runs the tests that do not need CAMB: start
  it by hand (Run workflow) after changing C code or `setup.py`. To release, set `__version__` in `src/hiphi/__init__.py` and
  push the tag `vX.Y.Z`, which also uploads to PyPI.
- C code is C99 for gcc and clang, without warnings from `-Wall -Wextra` (checked in the CI). Integers for sizes and offsets are
  `int64_t` (`ctypes.c_int64`), not `long`, which has 32 bits on Windows.
- After larger changes of C code run its tests with the sanitizers, in a copy of the source without built kernels (`*.so`):
  `CC="gcc -g -fsanitize=address,undefined" LD_PRELOAD=$(gcc -print-file-name=libasan.so) ASAN_OPTIONS=detect_leaks=0
  HIPHI_CACHE=$(mktemp -d) PYTHONPATH=src pytest tests/test_n32.py`

## Code style

- Python >= 3.11, with current syntax (ruff applies the pyupgrade rules). Settings are in `pyproject.toml`.
- **Do not run `ruff format`** or other formatters: layout is by hand and compact, with wrapped formulas and calls aligned
  with the opening bracket, so that the terms of an equation stay together. Ruff only fixes spacing, blank lines and imports.
- Lines to 120 characters, up to 140 where that keeps a formula together. Double quotes.
- Short mathematical names (`l`, `L`, `Cl`, `clpp`, lambdas for small formulas) are fine. Docstrings give the definition,
  units and accuracy; comments say why, in a few words.
- Numerical loops: vectorized numpy, or a C kernel with OpenMP. Take the number of threads from `config`, not from a constant.
- Errors in the input raise `ValueError` with the name of the argument; loss of accuracy gives a warning (`RuntimeWarning`).

## Conventions

- Spectra are raw C_l from l = 0 (index = multipole), in muK^2 from `camb_spectra`; noise in muK-arcmin, beams as FWHM in arcmin.
  TEB matrices have shape `(lmax + 1, 3, 3)`.
- `_{+-2}X = -(E +- iB)`, so that the spin-2 map is Q +- iU, as in ducc0 and healpy. Harmonic coefficients are in the healpy
  layout (m >= 0); the output of `qe_alm` is the full array `[L, Lmax + M]`.
- The deflection is `grad phi + (-d_y Omega, d_x Omega)`, with the sign of healpy and lenspyx. `Omega` is the curl
  potential, `omega` the field rotation.
- The low-level classes (`FullSkyBiases`, `FlatSkyBiases`, `FlatN2`, ...) return unnormalized biases; `Reconstruction` and
  `IterativeLensing` divide by the true response and give the convergence by default (`norm="kappa"`).
- Responses use the lensed gradient spectra, with the perpendicular part, not the unlensed or lensed ones.

## Tests

- Prefer an independent check (dense matrices, another method, a finite difference, simulations) to stored numbers, with a
  tolerance set by the known accuracy. Do not loosen a tolerance to make a test pass.
- Use the smallest problem that tests the point, and the `cmb` fixture for spectra. Mark tests of more than about 10 s on one
  core `medium`, and of minutes `slow`.
- `docs/validation.md` lists the comparisons with other codes and simulations: update it with new ones.
