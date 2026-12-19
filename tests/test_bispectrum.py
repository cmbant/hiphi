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


def test_pair_loops_symmetry(kern):
    """K(q) = K(L1 + L2 - q) for x = y (exchange of the two first-order links), up to quadrature."""
    rec, _ = kern
    k = rec.bispectrum(nr=192, nphi=128)
    v1, v2, _ = k.vectors(300, 200, 400)
    q = np.array([[120.0, 35.0], [-60.0, 210.0]])
    _, _, Ka, _ = k.pair_loops(v1, v2, rec.clpp, q=(q, np.ones(2)))
    _, _, Kb, _ = k.pair_loops(v1, v2, rec.clpp, q=(v1 + v2 - q, np.ones(2)))
    assert np.allclose(Ka, Kb, rtol=2e-2)


def test_validation(kern):
    rec, k = kern
    with pytest.raises(ValueError, match="triangle"):
        k.R(10, 10, 300)
    with pytest.raises(ValueError, match=">= 1"):
        k.S(200, 200, 0)
    with pytest.raises(ValueError, match="Lmax"):
        k.T0(1200, 900, 900)
    with pytest.raises(ValueError, match="kinds"):
        k.R(300, 200, 400, kinds=("phi", "phi"))
    with pytest.raises(ValueError, match="positive"):
        rec.bispectrum(edge=0)
    short = rec.bispectrum(f2="grad")
    short.Cg = short.Cg[:600]
    with pytest.raises(ValueError, match="response spectra"):
        short.R(300, 200, 400)
    # one response array for x = y = z; full-sky and grid responses agree at these L
    kr = rec.bispectrum(resp=rec.flat.response(np.arange(801)))
    assert np.isclose(kr.T0(300, 200, 400), k.T0(300, 200, 400), rtol=2e-3)


def test_three_estimators_and_curl(cmb):
    """T0 of three different estimators is symmetric under joint permutations of estimators and multipoles;
    reconstructions with different noise are refused; a curl estimator has a (lens, curl) second-order response."""
    exp = qb.Experiment(delta_T=6.0, fwhm=1.4, lmin=30, lmax_T=300, lmax_P=300)
    a = qb.Reconstruction(exp, "T", spec=cmb, perp=False)
    b = qb.Reconstruction(exp, "EB", spec=cmb, perp=False)
    c = qb.Reconstruction(exp, "TEB", spec=cmb, perp=False)
    t1 = a.bispectrum(b, c, nr=256, nphi=192).T0(200, 150, 250)
    t2 = b.bispectrum(a, c, nr=256, nphi=192).T0(150, 200, 250)
    t3 = c.bispectrum(b, a, nr=256, nphi=192).T0(250, 150, 200)
    assert np.ptp([t1, t2, t3]) < 3e-2 * abs(t1)
    with pytest.raises(ValueError, match="spectra|covariance"):
        a.bispectrum(qb.Reconstruction(qb.Experiment(delta_T=9.0, fwhm=1.4, lmin=30, lmax_T=300, lmax_P=300), "T",
                                       spec=cmb))
    w = qb.Reconstruction(exp, "EB", spec=cmb, perp=False, curl=True).bispectrum(nr=256, nphi=192)
    assert abs(w.R(200, 150, 250, kinds=("lens", "curl"))) > 0


def test_T2loop_symmetry(kern):
    rec, _ = kern
    k = rec.bispectrum(nr=96, nphi=64)
    v1, v2, v3 = k.vectors(300, 200, 400)
    a = k.T2loop(v1, v2, rec.clpp, nq=(12, 8))
    b = k.T2loop(v2, v1, rec.clpp, nq=(12, 8))
    assert np.isclose(a, b, rtol=3e-2)
