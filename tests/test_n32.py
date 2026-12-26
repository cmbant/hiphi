"""N^(3/2) of a lens bispectrum, and N1 from the power of any field (Monte Carlo: tests/mc_n32_check.py)."""
import numpy as np
import pytest
from conftest import setup

import hiphi
from hiphi import spectra
from hiphi.flatsky.n32 import phi_bispectrum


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
    m = hiphi.FlatN32(est, est, C, B, bnorm="phi", dl=60.0, qmax=700.0, gradgrad=cmb["gradgrad"] if exact else None,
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
        m = [hiphi.FlatN32(est("EB"), est("EB"), C, B, bnorm="phi", dl=20.0, qmax=500.0, nthreads=n) for n in (1, 4)]
        a, b = (x.N32u([30, 90, 400], nq=(6, 8)) for x in m)
        assert a[0] != 0 and a[1] != 0 and a[2] == 0
        assert np.allclose(a, b, rtol=1e-12)
        ad = m[0].N32u([30, 90], nq=(6, 8), single=False)
        assert np.allclose(m[0].N32u([30, 90], nq=(6, 8), half=False, single=False), ad, rtol=1e-10)
        assert np.allclose(a[:2], ad, rtol=1e-5)
    # An empty-lattice L (L = 400) does not disable half-circle reflection symmetry for the batch
    m1 = hiphi.FlatN32(est("EB"), est("EB"), C, local(cl), bnorm="phi", dl=20.0, qmax=500.0, nthreads=1)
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
    T = hiphi.TabulatedBispectrum(B, 2500)
    a, b, u = np.random.default_rng(1).uniform(size=(3, 5000))
    a = np.exp(np.log(3) + a * np.log(400))
    b = a + b * (1200 - a)
    c = b + u * a
    r = T(c, a, b) / B(a, b, c) - 1
    assert np.median(np.abs(r)) < 1e-3 and np.percentile(np.abs(r), 95) < 0.02
    assert T(100.0, 100.0, 300.0) == 0 and T(100.0, 2400.0, 2499.0) > 0 and T(100.0, 2450.0, 2510.0) == 0
    # Smooth equilateral, isosceles, and collinear flat-sky (c = a + b + 0.5) triangles
    for tri in ((500.0, 500.0, 500.0), (500.0, 500.0, 700.0), (30.0, 1000.0, 1030.5)):
        assert np.isclose(T(*tri), B(*tri), rtol=1e-3)
    # Exact reproduction of a cubic polynomial in the spline coordinates (lb, s, u)
    Lmin, Lmax, sh = 2.0, 200.0, 0.5
    lnmin, lnr = np.log(Lmin), np.log(Lmax / Lmin)

    def cubic(L1, L2, L3):
        x, y, z = np.sort([L1, L2, L3], axis=0)
        f0 = (np.log(y) - lnmin) / lnr
        f01 = (np.log(x) - lnmin) / lnr                       # = f0 * f1, smooth at y = Lmin
        f2 = (z - y) / (x + sh)
        return (1.2 + 0.7 * f0 - 0.5 * f01 + 0.3 * f0 * f2**2 + 0.9 * f2**3 - 0.4 * f0**3) / (x * y * z)

    Tc = hiphi.TabulatedBispectrum(cubic, Lmax, Lmin=Lmin, n=(10, 9, 8), slope=1.0, shift=sh)
    rng = np.random.default_rng(7)
    y = np.exp(lnmin + rng.uniform(0.05, 0.95, 200) * lnr)
    x = np.exp(lnmin + rng.uniform(0.0, 1.0, 200) * (np.log(y) - lnmin))
    z = np.minimum(y + rng.uniform(0.0, 1.0, 200) * (x + sh), Lmax)
    assert np.allclose(Tc(z, x, y), cubic(x, y, z), rtol=1e-12, atol=0)
    # Pickling round-trip and validation
    import pickle
    T2 = pickle.loads(pickle.dumps(Tc))
    assert np.array_equal(T2(z, x, y), Tc(z, x, y))
    for bad in (dict(Lmin=0), dict(Lmin=3000), dict(n=(3, 8, 8)), dict(shift=-0.1)):
        with pytest.raises(ValueError):
            hiphi.TabulatedBispectrum(B, 2500, **bad)


def test_single_batch_aliasing_and_fallbacks(cmb):
    """Single-precision scaling invariance, batching, cross-spectra, qmax > lr + lmax aliasing, and non-symmetric fallbacks."""
    est = setup(cmb, 100)[3]
    C = spectra.matrices(cmb, 400)[1]
    cl = np.asarray(cmb["pp"])
    B = local(cl)
    # Extreme scale invariance in single precision and batch=1 vs batch=8
    m_lo = hiphi.FlatN32(est("EB"), est("EB"), C, lambda *L: 1e-20 * B(*L), bnorm="phi", dl=20.0, qmax=300.0, nthreads=2)
    m_hi = hiphi.FlatN32(est("EB"), est("EB"), C, lambda *L: 1e20 * B(*L), bnorm="phi", dl=20.0, qmax=300.0, nthreads=2)
    v_lo = m_lo.N32u([30, 80], nq=(6, 8), single=True) * 1e20
    v_hi = m_hi.N32u([30, 80], nq=(6, 8), single=True) * 1e-20
    v_d = m_lo.N32u([30, 80], nq=(6, 8), single=False, batch=1) * 1e20
    assert np.allclose(v_lo, v_hi, rtol=1e-5) and np.allclose(v_lo, v_d, rtol=1e-5)
    # Cross-spectra (auto=False) and curl: half=None matches half=False; empty-lattice cross-spectrum keeps auto=False
    for x, y in ((est("T"), est("EB")), (est("EB"), est("EB", curl=True))):
        mc = hiphi.FlatN32(x, y, C, B, bnorm="phi", dl=20.0, qmax=300.0, nthreads=2)
        assert np.allclose(mc.N32u([40, 80], nq=(6, 8), single=False),
                           mc.N32u([40, 80], nq=(6, 8), half=False, single=False), rtol=1e-10)
        assert not mc._prep(201)["auto"] and mc._pack_L(x, 201)[0].nterms == 0
    # the same estimator twice with spectra that are not Hermitian: no symmetry of an auto-spectrum
    Cn = C.copy()
    Cn[:, 1, 0] *= 1.5
    e1 = est("TEB")
    v1, v2 = (hiphi.FlatN32(e1, y, Cn, B, bnorm="phi", dl=20.0, qmax=300.0).N32u([40], nq=(4, 8), single=False) for y in (e1, est("TEB")))
    assert np.allclose(v1, v2, rtol=1e-12)
    # Integer-L packing must not extrapolate h_L past Lmax = 2*lmax into ring_P, and N32u leaves no dead scratch buffers
    assert m_lo._pack_L(m_lo.x, 201)[0].nterms == 0 and m_lo.ring_P(201, np.array([10.0, 0.0])) == 0j
    assert len(m_lo._bufs) == 0
    # Balanced batch splitting matches single-batch evaluation
    Ls5 = [20, 40, 60, 80, 100]
    assert np.allclose(m_lo.N32u(Ls5, nq=(4, 8), batch=2), m_lo.N32u(Ls5, nq=(4, 8), batch=5), rtol=1e-12)
    # qmax well above the cuts of the CMB: the lattice of ring_P must cover all lens modes
    class Large(hiphi.FlatN32):
        n_P = property(lambda self: 2 * super().n_P)

    q = np.array([70.0, 50.0])
    Cshort = spectra.matrices(cmb, 180)[1]
    ms, ml = (c(est("T"), est("T"), Cshort, B, bnorm="phi", dl=40.0, qmax=900.0, nthreads=1) for c in (hiphi.FlatN32, Large))
    assert ml.n_P > ms.n_P and np.isclose(ms.ring_P(60, q), ml.ring_P(60, q), rtol=1e-10, atol=0)
    assert np.allclose((ms.ring32(60, q), ms.ring_P(60, q)), ms.pair_direct(60, q), rtol=1e-10)
    # Mixed-parity real auto-spectrum (lens + curl: refl=False, auto=True) and complex estimator (use_spin_red=False)
    e_l, e_c = est("EB"), est("EB", curl=True)
    e_mix = hiphi.Estimator(list(e_l.terms) + list(e_c.terms), e_l.F, "lens")
    mm = hiphi.FlatN32(e_mix, e_mix, C, B, bnorm="phi", dl=30.0, qmax=300.0, nthreads=1)
    assert np.allclose(mm.N32u([60], nq=(4, 8), single=False),
                       mm.N32u([60], nq=(4, 8), half=False, single=False), rtol=1e-10)
    e_cplx = hiphi.Estimator(list(e_l.terms) + [hiphi.Term(t.A, t.B, 1j * np.asarray(t.h)) for t in e_c.terms], e_l.F, "lens")
    mcx = hiphi.FlatN32(e_cplx, e_cplx, C, B, bnorm="phi", dl=30.0, qmax=300.0, nthreads=1)
    assert not mcx._prep(60)["use_spin_red"]
    assert np.allclose((mcx.ring32(60, q), mcx.ring_P(60, q)), mcx.pair_direct(60, q), rtol=1e-10)
    assert np.allclose(mcx.N32u([60], nq=(4, 8), single=False),
                       mcx.N32u([60], nq=(4, 8), half=False, single=False), rtol=1e-10)


def test_mean_mirror_and_validation(cmb):
    """FlatKernels mean2u/N32_M/N32_cross mirror symmetry, tabulate with bnorm='phi', and edge-case validation."""
    e = hiphi.Experiment(delta_T=2.0, fwhm=1.4, lmin=10, lmax_T=200, lmax_P=200)
    t, p, c = (hiphi.Reconstruction(e, f, curl=cu, spec=cmb, Lmax=220) for f, cu in (("T", False), ("EB", False), ("EB", True)))
    kk = np.asarray(cmb["kk"])
    B, Ls = local(kk), [40, 140]
    for rec in (t, p, c):
        k = rec.bispectrum(_noise=False)
        for fn in (k.N32_M, k.N32_cross):
            a = fn(Ls, B, nq=(16, 12), qmax=1000.0, mirror=True)
            b = fn(Ls, B, nq=(16, 12), qmax=1000.0, mirror=False)
            assert np.allclose(a, b, rtol=1e-11, atol=1e-15 * np.max(np.abs(b), initial=1.0))
    # Mixed-parity estimator (mirror probe must fall back cleanly to full grid)
    e_mix = hiphi.Estimator(list(p.est.terms) + list(c.est.terms), p.est.F, "lens")
    rmix = hiphi.Reconstruction(e, est=e_mix, spec=cmb, Lmax=220)
    km = rmix.bispectrum(_noise=False)
    assert np.allclose(km.N32_M(Ls, B, nq=(12, 12), qmax=1000.0, mirror=True),
                       km.N32_M(Ls, B, nq=(12, 12), qmax=1000.0, mirror=False), rtol=1e-11)
    # tabulate=True with bnorm='phi' and with L=0 in Ls
    Bp = lambda *L: B(*L) / np.prod([x * (x + 1) / 2 for x in L], axis=0)                                     # noqa: E731
    kw = dict(dl=20.0, nq=(8, 8), nq_mean=(16, 12), qmax=1000.0)
    v_ex = p.N32([0, 60, 140], Bp, bnorm="phi", **kw)
    v_tb = p.N32([0, 60, 140], Bp, bnorm="phi", tabulate=True, **kw)
    assert v_ex[0] == 0.0 and v_tb[0] == 0.0
    assert np.allclose(v_tb[1:], v_ex[1:], rtol=5e-3)
    # Empty Ls and error handling
    assert len(p.N32([], B, **kw)) == 0 and len(p.N32_cross([], B)) == 0
    assert len(t.cross(p).N32([], B, **kw)) == 0
    m0, p0 = p.N32([], B, parts=True, **kw)
    assert len(m0) == 0 and len(p0) == 0
    kp = p.bispectrum(_noise=False)
    assert len(kp.N32_M([], B, qmax=1000.0)) == 0 and len(kp.N32_cross([], B, qmax=1000.0)) == 0
    assert kp.N32_M([0], B, qmax=1000.0)[0] == 0.0 and kp.N32_cross([0], B, qmax=1000.0)[0] == 0.0
    with pytest.raises(ValueError):
        kp.N32_M([500], B, qmax=1000.0)
    with pytest.raises(ValueError):
        kp.N32_cross(Ls, B, qmin=100.0, qmax=50.0)
    with pytest.raises(TypeError):
        p.N32(Ls, B, unknown_opt=True)
    # Non-lensing field (amp) N32
    amp = hiphi.Reconstruction(e, "T", field="amp", spec=cmb, Lmax=220)
    va = amp.N32([40, 140], B, **kw)
    assert np.all(np.isfinite(va)) and np.any(va != 0)


def test_phi_bispectrum():
    b = phi_bispectrum(lambda *L: np.ones_like(L[0]), "kappa", 0.5, 2.0, 100.0)
    f = lambda L: L * (L + 1) / 2                                                                            # noqa: E731
    assert np.isclose(b(10.5, 20.5, 25.5), 1 / (f(10) * f(20) * f(25)))
    assert np.array_equal(b(np.array([1.0, 50.0, 101.0]), 60.0, 60.0) > 0, [False, True, False])
    with pytest.raises(ValueError, match="finite real array"):
        phi_bispectrum(lambda *L: np.ones(3))(np.arange(5.0) + 2, 3.0, 3.0)


def test_reconstruction(cmb):
    """Consistency of the methods: parts, normalizations, cross-spectra, linearity and the correlation with the lenses."""
    e = hiphi.Experiment(delta_T=2.0, fwhm=1.4, lmin=10, lmax_T=300, lmax_P=300)
    t, p = (hiphi.Reconstruction(e, f, spec=cmb, Lmax=320) for f in ("T", "EB"))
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
    w = hiphi.Reconstruction(e, "EB", curl=True, spec=cmb, Lmax=320)
    m, r = w.N32(Ls, B, parts=True, **kw)
    assert np.all(np.abs(m) < 1e-6 * np.abs(r)) and np.all(np.isfinite(r))
    with pytest.raises(ValueError, match="multipoles must be"):
        p.N32([321], B)


@pytest.mark.slow
def test_convergence(cmb):
    e = hiphi.Experiment(delta_T=2.0, fwhm=1.4, lmin=10, lmax_T=500, lmax_P=500)
    r = hiphi.Reconstruction(e, "T", spec=cmb, Lmax=500)
    B = local(np.asarray(cmb["kk"]))
    a, *b = (np.array(r.N32([60, 300], B, parts=True, qmax=1200.0, **kw)) for kw in ({}, dict(dl=5.0), dict(nq=(40, 16), nq_mean=(64, 48))))
    assert all(np.allclose(a, x, rtol=0.02) for x in b)


@pytest.mark.parametrize("fields, curl", [("T", False), ("EB", False), ("EB", True)])
def test_n1_field(cmb, fields, curl):
    """FlatKernels.N1: that of the lenses, and of the curl and rotation (or tau) power."""
    e = hiphi.Experiment(delta_T=2.0, fwhm=1.4, lmin=10, lmax_T=400, lmax_P=400)
    r = hiphi.Reconstruction(e, fields, curl=curl, spec=cmb, Lmax=400)
    k, Ls = r.bispectrum(), [50, 200, 350]
    n1 = r.flat.N1u_points(Ls, r.clpp, dl=8.0) / np.abs(r.flat.response(Ls)) ** 2 * hiphi.field_norm(np.array(Ls), "kappa", r.field) ** 2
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


def test_table_checks(cmb):
    """A function that is not symmetric cannot be tabulated, and a table that ends below qmax gives a warning."""
    from hiphi.flatsky.n32 import TabulatedBispectrum
    with pytest.raises(ValueError, match="not symmetric"):
        TabulatedBispectrum(lambda a, b, c: 1 / (a * b * (c + 10.0)), 1000.0)
    exp = hiphi.Experiment(delta_T=6.0, fwhm=1.4, lmin=10, lmax_T=200, lmax_P=200)
    rec = hiphi.Reconstruction(exp, "T", spec=cmb, Lmax=220)
    T = TabulatedBispectrum(lambda a, b, c: 1 / (a * b * c), 400.0)
    with pytest.warns(UserWarning, match="ends at 400"):
        rec.N32([100], T, dl=25.0, nq=(6, 8), nq_mean=(8, 8), qmax=600.0)
    k = rec.bispectrum(nr=48, nphi=32)
    with pytest.warns(UserWarning, match="ends at 400"):
        k.rings(100, 100, 100, rec.clpp, T, n=2 ** 8, nrep=2, qmax=600.0)
