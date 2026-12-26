"""N^(3/2) of a lens bispectrum, and N1 from the power of any field (Monte Carlo: tests/mc_n32_check.py)."""
import numpy as np
import pytest
from conftest import setup

import qebias as qb
from qebias import spectra
from qebias.flatsky.n32 import phi_bispectrum


def local(cl, a=1.0):
    """The bispectrum 2 a (C1 C2 + C1 C3 + C2 C3)."""
    def B(L1, L2, L3):
        c = [np.interp(x, np.arange(len(cl)), cl) for x in (L1, L2, L3)]
        return 2 * a * (c[0] * c[1] + c[0] * c[2] + c[1] * c[2])
    return B


@pytest.mark.parametrize("fields, curl, exact", [("T", False, False), ("EB", False, True), ("TEB", False, True), ("TEB", True, False)])
def test_pair_direct(cmb, fields, curl, exact):
    """The FFT sums of the two regions of the pair term against sums over the lattice."""
    est = setup(cmb, 300)[3](fields, curl)
    if exact and "gradgrad" not in cmb:
        pytest.skip("needs the gradient-gradient spectra of CAMB 2.0.6")
    _, C, Cperp = spectra.matrices(cmb, 1500, perp=True)
    B = local(np.asarray(cmb["pp"]), 1e4)
    m = qb.FlatN32(est, est, C, B, bnorm="phi", dl=60.0, qmax=700.0, gradgrad=cmb["gradgrad"] if exact else None,
                   Cperp=Cperp if exact else None)
    q = np.array([120.0, 70.0])
    want = m.pair_direct(100, q)
    assert np.all(np.abs(want) > 0)
    assert np.allclose((m.ring32(100, q), m.ring_P(100, q)), want, rtol=1e-10)


def test_threads_and_symmetry(cmb):
    """The same result from any number of threads; no lattice points at high L; the reflection check for a bispectrum
    without the middle lens modes."""
    est = setup(cmb, 100)[3]
    C = spectra.matrices(cmb, 1000)[1]
    cl = np.asarray(cmb["pp"]).copy()
    for B in (local(cl), local(np.where(np.arange(len(cl)) < 60, cl, 0))):
        m = [qb.FlatN32(est("EB"), est("EB"), C, B, bnorm="phi", dl=20.0, qmax=500.0, nthreads=n) for n in (1, 4)]
        a, b = (x.N32u([30, 90, 400], nq=(6, 8)) for x in m)
        assert a[0] != 0 and a[1] != 0 and a[2] == 0
        assert np.allclose(a, b, rtol=1e-12)
        assert np.allclose(m[0].N32u([30, 90], nq=(6, 8), half=False), a[:2], rtol=1e-10)
    # An empty-lattice L (L = 400) does not disable half-circle reflection symmetry for the batch
    m1 = qb.FlatN32(est("EB"), est("EB"), C, local(cl), bnorm="phi", dl=20.0, qmax=500.0, nthreads=1)
    cnt = []
    orig_lp = m1.loop_P
    m1.loop_P = lambda P: (cnt.append(1), orig_lp(P))[1]
    m1.N32u([30, 90], nq=(4, 8))
    k_half = len(cnt)
    cnt.clear()
    m1.N32u([30, 90, 400], nq=(4, 8))
    assert len(cnt) == k_half


def test_table(cmb):
    pytest.importorskip("scipy")
    B = local(np.asarray(cmb["kk"]))
    T = qb.TabulatedBispectrum(B, 2500)
    a, b, u = np.random.default_rng(1).uniform(size=(3, 5000))
    a = np.exp(np.log(3) + a * np.log(400))
    b = a + b * (1200 - a)
    c = b + u * a
    r = T(c, a, b) / B(a, b, c) - 1
    assert np.median(np.abs(r)) < 1e-3 and np.percentile(np.abs(r), 95) < 0.02
    assert T(100.0, 100.0, 300.0) == 0 and T(100.0, 2400.0, 2499.0) > 0 and T(100.0, 2450.0, 2510.0) == 0


def test_phi_bispectrum():
    b = phi_bispectrum(lambda *L: np.ones_like(L[0]), "kappa", 0.5, 2.0, 100.0)
    f = lambda L: L * (L + 1) / 2                                                                            # noqa: E731
    assert np.isclose(b(10.5, 20.5, 25.5), 1 / (f(10) * f(20) * f(25)))
    assert np.array_equal(b(np.array([1.0, 50.0, 101.0]), 60.0, 60.0) > 0, [False, True, False])
    with pytest.raises(ValueError, match="finite real array"):
        phi_bispectrum(lambda *L: np.ones(3))(np.arange(5.0) + 2, 3.0, 3.0)


def test_reconstruction(cmb):
    """Consistency of the methods: parts, normalizations, cross-spectra, linearity and the correlation with the lenses."""
    e = qb.Experiment(delta_T=2.0, fwhm=1.4, lmin=10, lmax_T=300, lmax_P=300)
    t, p = (qb.Reconstruction(e, f, spec=cmb, Lmax=320) for f in ("T", "EB"))
    kk, pp = np.asarray(cmb["kk"]), np.asarray(cmb["pp"])
    B, Ls = local(kk), [40, 200]
    kw = dict(dl=15.0, nq=(10, 8), nq_mean=(24, 16))
    mean, pair = p.N32(Ls, B, parts=True, **kw)
    assert np.all(mean != 0) and np.all(pair != 0) and np.isrealobj(mean) and np.isrealobj(pair)
    assert np.allclose(p.N32(Ls, lambda *L: 3 * B(*L), **kw), 3 * (mean + pair), rtol=1e-10)
    assert np.allclose(p.cross(p).N32(Ls, B, **kw), mean + pair, rtol=1e-10)
    # phi in place of kappa, for the input and output
    f = [np.interp(np.arange(len(kk)), np.arange(len(kk)), np.arange(len(kk)) * (np.arange(len(kk)) + 1.0) / 2)][0]
    Bp = lambda *L: B(*L) / np.prod([x * (x + 1) / 2 for x in L], axis=0)                                     # noqa: E731
    assert np.allclose(p.N32(Ls, Bp, bnorm="phi", norm="phi", **kw) * f[Ls] ** 2, mean + pair, rtol=1e-9)
    # the mean term is twice the correlation of the second-order mean with the lenses, for one estimator
    c = p.N32_cross(Ls, B, nq=(24, 16))
    assert np.allclose(2 * c, mean, rtol=1e-2)
    # cross-spectra: Hermitian; the mean term is the sum of those of the two estimators
    x, y = t.cross(p).N32(Ls, B, parts=True, **kw), p.cross(t).N32(Ls, B, parts=True, **kw)
    assert np.allclose(x, y, rtol=1e-8)
    assert np.allclose(x[0], c + t.N32_cross(Ls, B, nq=(24, 16)), rtol=2e-2, atol=1e-2 * np.abs(c).max())
    # curl: no mean term with the lenses
    w = qb.Reconstruction(e, "EB", curl=True, spec=cmb, Lmax=320)
    m, r = w.N32(Ls, B, parts=True, **kw)
    assert np.all(np.abs(m) < 1e-6 * np.abs(r)) and np.all(np.isfinite(r))
    with pytest.raises(ValueError, match="multipoles must be"):
        p.N32([321], B)


@pytest.mark.slow
def test_convergence(cmb):
    e = qb.Experiment(delta_T=2.0, fwhm=1.4, lmin=10, lmax_T=500, lmax_P=500)
    r = qb.Reconstruction(e, "T", spec=cmb, Lmax=500)
    B = local(np.asarray(cmb["kk"]))
    a, *b = (np.array(r.N32([60, 300], B, parts=True, qmax=1200.0, **kw)) for kw in ({}, dict(dl=5.0), dict(nq=(40, 16), nq_mean=(64, 48))))
    assert all(np.allclose(a, x, rtol=0.02) for x in b)


@pytest.mark.parametrize("fields, curl", [("T", False), ("EB", False), ("EB", True)])
def test_n1_field(cmb, fields, curl):
    """FlatKernels.N1: that of the lenses, and of the curl and rotation (or tau) power."""
    e = qb.Experiment(delta_T=2.0, fwhm=1.4, lmin=10, lmax_T=400, lmax_P=400)
    r = qb.Reconstruction(e, fields, curl=curl, spec=cmb, Lmax=400)
    k, Ls = r.bispectrum(), [50, 200, 350]
    n1 = r.flat.N1u_points(Ls, r.clpp, dl=8.0) / np.abs(r.flat.response(Ls)) ** 2 * qb.field_norm(np.array(Ls), "kappa", r.field) ** 2
    a = k.N1(Ls, r.clpp, qmax=800.0)                           # (the lenses of N1u_points reach 2 lmax)
    assert np.allclose(a, n1, rtol=0.03, atol=0.02 * np.abs(n1).max()), a / n1
    cl = np.asarray(cmb["pp"]) / 1000
    for f in ("curl", "tau" if fields == "T" else "rot"):
        a = k.N1(Ls, cl, f, nq=(12, 8))
        assert np.all(np.isfinite(a)) and np.any(a != 0)
        assert np.allclose(k.N1(Ls, 2 * cl, f, nq=(12, 8)), 2 * a, rtol=1e-12)
        assert np.allclose(k.N1(Ls, cl, f, norm="phi", nq=(12, 8)) * (np.array(Ls) * (np.array(Ls) + 1.0) / 2) ** 2, a, rtol=1e-10)
    with pytest.raises(ValueError, match="kinds"):
        k.N1(Ls, cl, "phi")
