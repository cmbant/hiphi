"""Flat-sky bispectrum kernels (flatsky.bispectrum): symmetries, the minimum-variance identity T0 = N0_{L3} S, the
grid response against FlatSkyBiases, and triangles with an L = 1 side.  (Validated against the paper code
lensing_bispectrum/code/qe.py to 0.1-0.3%, not repeated here.)"""
import numpy as np
import pytest

import qebias as qb


@pytest.fixture(scope="module")
def kern(cmb):
    exp = qb.Experiment(delta_T=6.0, fwhm=1.4, lmin=30, lmax_T=500, lmax_P=500)
    rec = qb.Reconstruction(exp, "T", spec=cmb, perp=False)
    return rec, rec.bispectrum()


def test_grid_response(kern):
    rec, k = kern
    Ls = [40, 300, 800]
    R = rec.flat.response(Ls)
    for L, r in zip(Ls, R):
        assert abs(k.R_of(k.x, L).real / r - 1) < 1e-3


def test_symmetries(kern):
    _, k = kern
    assert np.isclose(k.S(300, 200, 400), k.S(200, 300, 400), rtol=2e-2)
    assert np.isclose(k.R(300, 200, 400), k.R(300, 400, 200), rtol=1e-10)
    t = [k.T0(*p) for p in ((300, 200, 400), (200, 400, 300), (400, 300, 200))]
    assert np.ptp(t) < 2e-2 * abs(t[0])


def test_cartesian_grid(kern):
    rec, k = kern
    c = rec.bispectrum(grid="cart", dl=2)
    for f in ("R", "S", "T0"):
        assert np.isclose(getattr(c, f)(300, 200, 400), getattr(k, f)(300, 200, 400), rtol=2e-2)


def test_mv_identity(kern):
    """For minimum-variance weights the Gaussian bispectrum is N0_{L3} times the response kernel S."""
    _, k = kern
    L1, L2, L3 = 300, 200, 400
    n3 = L3 * (L3 + 1) / 2
    assert np.isclose(k.T0(L1, L2, L3), k.S(L1, L2, L3) * n3 ** 2 / k.R_of(k.x, L3).real, rtol=2e-3)


def test_L1_triangles(kern):
    _, k = kern
    for tri in ((1, 300, 300), (300, 1, 300), (300, 300, 1), (1, 1, 1)):
        for v in (k.R(*tri), k.S(*tri), k.T0(*tri)):
            assert np.isfinite(v)
