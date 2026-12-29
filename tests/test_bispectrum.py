"""Flat-sky bispectrum kernels (flatsky.bispectrum): symmetries, the minimum-variance identity T0 = N0_{L3} S, the
grid response against FlatSkyBiases, and triangles with an L = 1 side."""
import numpy as np
import pytest
from scipy.stats import qmc

import hiphi
from hiphi.estimators import Estimator
from hiphi.flatsky import FlatKernels


@pytest.fixture(scope="module")
def kern(cmb):
    exp = hiphi.Experiment(delta_T=6.0, fwhm=1.4, lmin=30, lmax_T=500, lmax_P=500)
    rec = hiphi.Reconstruction(exp, "T", spec=cmb, perp=False)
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
    exp = hiphi.Experiment(delta_T=6.0, fwhm=1.4, lmin=30, lmax_T=300, lmax_P=300)
    a = hiphi.Reconstruction(exp, "T", spec=cmb, perp=False)
    b = hiphi.Reconstruction(exp, "EB", spec=cmb, perp=False)
    c = hiphi.Reconstruction(exp, "TEB", spec=cmb, perp=False)
    t1 = a.bispectrum(b, c, nr=256, nphi=192).T0(200, 150, 250)
    t2 = b.bispectrum(a, c, nr=256, nphi=192).T0(150, 200, 250)
    t3 = c.bispectrum(b, a, nr=256, nphi=192).T0(250, 150, 200)
    assert np.ptp([t1, t2, t3]) < 3e-2 * abs(t1)
    with pytest.raises(ValueError, match="spectra|covariance"):
        a.bispectrum(hiphi.Reconstruction(hiphi.Experiment(delta_T=9.0, fwhm=1.4, lmin=30, lmax_T=300, lmax_P=300), "T",
                                          spec=cmb))
    w = hiphi.Reconstruction(exp, "EB", spec=cmb, perp=False, curl=True).bispectrum(nr=256, nphi=192)
    assert abs(w.R(200, 150, 250, kinds=("lens", "curl"))) > 0


def test_T2loop_symmetry(kern):
    rec, _ = kern
    k = rec.bispectrum(nr=96, nphi=64)
    v1, v2, v3 = k.vectors(300, 200, 400)
    a = k.T2loop(v1, v2, rec.clpp, nq=(12, 8))
    b = k.T2loop(v2, v1, rec.clpp, nq=(12, 8))
    assert np.isclose(a, b, rtol=3e-2)


def test_bugfixes_and_c_rounding(cmb):
    """Regression tests for resp= parsing, _check_L with resp, zero response handling, pair_loops S3 with
    non-lensing kinds, y-z compatibility check, R_of sharing, and C-kernel rounding identity vs NumPy."""
    exp = hiphi.Experiment(delta_T=6.0, fwhm=1.4, lmin=30, lmax_T=300, lmax_P=300)
    rT = hiphi.Reconstruction(exp, "T", spec=cmb, Lmax=300, perp=True)
    rEB = hiphi.Reconstruction(exp, "EB", spec=cmb, Lmax=400, perp=True)
    rTEB = hiphi.Reconstruction(exp, "TEB", spec=cmb, Lmax=500, perp=True)
    rCurl = hiphi.Reconstruction(exp, "EB", field="curl", spec=cmb, Lmax=300, perp=True)

    # 1. resp=(Rx, None, None), unequal-length (Rx, Ry, Rz), and length-3 1D array
    k1 = rT.bispectrum(rEB, rTEB, nr=32, nphi=24, f2="grad", resp=(rT.response(), None, None))
    assert k1.resp[0] is not None and k1.resp[1] is None and k1.resp[2] is None
    assert np.isfinite(k1.T0(200, 150, 250))
    k2 = rT.bispectrum(rEB, rTEB, nr=32, nphi=24, f2="grad", resp=(rT.response(), rEB.response(), rTEB.response()))
    assert [len(r) for r in k2.resp] == [301, 401, 501]
    k3 = rT.bispectrum(nr=32, nphi=24, f2="grad", resp=np.array([0.0, 1.0, 2.0]))
    assert all(isinstance(r, np.ndarray) and len(r) == 3 for r in k3.resp)

    # 2. _check_L enforces estimator Lmax even when resp is longer
    r_short = hiphi.Reconstruction(exp, "T", spec=cmb, Lmax=150, perp=True)
    ks = r_short.bispectrum(nr=32, nphi=24, f2="grad", resp=rT.response())
    with pytest.raises(ValueError, match="Lmax"):
        ks.T0(151, 100, 100)

    # 3. pair_loops S3u stays lensing when kinds[0] != "lens"
    kt = rTEB.bispectrum(nr=32, nphi=24, f2="grad")
    v1, v2, _ = kt.vectors(200, 150, 250)
    q_pts = np.array([[80.0, 30.0], [-40.0, 110.0]])
    _, _, _, s3_ll = kt.pair_loops(v1, v2, cmb["pp"], q=(q_pts, np.ones(2)), kinds=("lens", "lens"))
    _, _, _, s3_cl = kt.pair_loops(v1, v2, cmb["pp"], q=(q_pts, np.ones(2)), kinds=("curl", "lens"))
    assert np.isclose(s3_cl, s3_ll, rtol=1e-14)

    # 4. Zero normalizing response (temperature curl at L=1 with full-sky resp) returns 0 cleanly (the polarization
    # curl dipole response is not zero: a curl dipole also rotates the polarization)
    rCurlT = hiphi.Reconstruction(exp, "T", field="curl", spec=cmb, Lmax=300)
    assert rCurlT.response()[1] == 0 and rCurl.response()[1] != 0
    kc = rCurlT.bispectrum(nr=32, nphi=24, f2="grad", resp=rCurlT.response())
    assert kc.R(1, 200, 200) == 0.0 and kc.S(1, 200, 200, field="curl") == 0.0 and kc.T0(1, 200, 200) == 0.0

    # 5. y-z compatibility checked when self.lmax < min(y.lmax, z.lmax)
    NT_a = hiphi.spectra.white_noise(6.0, 1.4, 200)
    NT_b = NT_a.copy()
    NT_b[101:] *= 5.0
    r_lo = hiphi.Reconstruction(hiphi.Experiment(6.0, 1.4, lmin=30, lmax_T=100, lmax_P=100, N_T=NT_a[:101]),
                                "T", spec=cmb, perp=False)
    r_ya = hiphi.Reconstruction(hiphi.Experiment(6.0, 1.4, lmin=30, lmax_T=200, lmax_P=200, N_T=NT_a),
                                "T", spec=cmb, perp=False)
    r_zb = hiphi.Reconstruction(hiphi.Experiment(6.0, 1.4, lmin=30, lmax_T=200, lmax_P=200, N_T=NT_b),
                                "T", spec=cmb, perp=False)
    with pytest.raises(ValueError, match="covariance"):
        r_lo.bispectrum(r_ya, r_zb, nr=32, nphi=24, f2="grad")

    # 6. Shared Estimator identity & R_of caching for rec.bispectrum()
    kd = rT.bispectrum(nr=32, nphi=24, f2="grad")
    assert kd.x is kd.y is kd.z
    kd.T0(200, 200, 200)
    assert len(kd._Rc) == 1

    # 7. C kernels match direct NumPy reference to rounding (exact f2 + Cperp + 3 distinct estimators)
    km = rCurl.bispectrum(rEB, rTEB, nr=20, nphi=16, f2="exact")
    v1, v2, v3 = km.vectors(200, 150, 250)
    l = km.lv
    Gxw = km.G(km.x, l, v1 - l) * km.w[:, None, None]
    r2_ref = np.einsum("nij,nij->", Gxw, km.f2(l, v1 - l, -v2[None], -v3[None], ("lens", "curl")))
    su_ref = 4 * np.einsum("nij,npq,nip,njq->", Gxw, km.G(km.y, -l, v2 + l),
                           km.pair(km.Ct, l), km.f(v1 - l, v2 + l, "curl"))
    t0_ref = 8 * np.einsum("nij,npq,nrs,nip,nqr,nsj->", Gxw, km.G(km.y, -l, v2 + l),
                           km.G(km.z, -v2 - l, v3 + v2 + l),
                           km.pair(km.Ct, l), km.pair(km.Ct, v2 + l), km.pair(km.Ct, l - v1), optimize=True)
    assert np.isclose(km.R2u(v1, -v2, -v3, ("lens", "curl")), r2_ref, rtol=1e-12)
    assert np.isclose(km.Su(v1, v2, "curl"), su_ref, rtol=1e-13)
    assert np.isclose(km.T0u(v1, v2), t0_ref, rtol=1e-13)


def test_R_batched(cmb):
    """Vectorized FlatKernels.R(L1, L2s, L3s) matches scalar R to round-off for lensing, curl, exact and grad f2."""
    exp = hiphi.Experiment(delta_T=6.0, fwhm=1.4, lmin=30, lmax_T=400, lmax_P=400)
    rk = hiphi.Reconstruction(exp, "TEB", spec=cmb, Lmax=600, perp=False)
    ro = hiphi.Reconstruction(exp, "EB", curl=True, spec=cmb, Lmax=600, perp=False)
    L1 = 250.0
    L2s = np.array([150.0, 200.0, 250.0, 350.0])
    L3s = np.array([200.0, 300.0, 250.0, 200.0])
    for rec, kinds in ((rk, ("lens", "lens")), (rk, ("curl", "lens")), (ro, ("lens", "lens"))):
        for f2 in ("exact", "grad"):
            k = rec.bispectrum(f2=f2, nr=48, nphi=32)
            batch = k.R(L1, L2s, L3s, kinds=kinds)
            scalar = np.array([k.R(L1, a, b, kinds=kinds) for a, b in zip(L2s, L3s)])
            assert batch.shape == L2s.shape
            assert np.allclose(batch, scalar, rtol=1e-12, atol=1e-14)
            # single-element array and empty array
            assert np.allclose(k.R(L1, L2s[:1], L3s[:1], kinds=kinds), scalar[:1], rtol=1e-12)
            assert len(k.R(L1, [], [], kinds=kinds)) == 0
    # zero response returns zeros
    rCurlT = hiphi.Reconstruction(exp, "T", curl=True, spec=cmb, Lmax=400)
    kc = rCurlT.bispectrum(f2="grad", nr=32, nphi=24, resp=rCurlT.response())
    z = kc.R(1.0, np.array([200.0, 250.0]), np.array([200.0, 250.0]))
    assert z.shape == (2,) and np.all(z == 0.0)
    # validation guards
    k = rk.bispectrum(f2="grad", nr=32, nphi=24)
    with pytest.raises(ValueError, match="scalar"):
        k.R(np.array([200.0, 250.0]), L2s[:2], L3s[:2])
    with pytest.raises(ValueError, match="triangle"):
        k.R(250.0, np.array([200.0, 10.0]), np.array([200.0, 10.0]))


def test_pair_kernels_and_T2(cmb):
    """Normalized triangle wrappers pair_kernels and T2 match manual normalization via hiphi.field_norm, handle zero
    responses, and obey curl parity."""
    exp = hiphi.Experiment(delta_T=6.0, fwhm=1.4, lmin=30, lmax_T=300, lmax_P=300)
    rk = hiphi.Reconstruction(exp, "TEB", spec=cmb, Lmax=500, perp=False)
    ro = hiphi.Reconstruction(exp, "EB", curl=True, spec=cmb, Lmax=500, perp=False)
    k = ro.bispectrum(rk, rk, f2="grad", nr=48, nphi=32)
    L1, L2, L3 = 200, 150, 250
    v1, v2, v3 = k.vectors(L1, L2, L3)
    qv, wq, K, Q = k.pair_kernels(L1, L2, L3, cmb["pp"], nq=(12, 8))
    _, _, Ku, S3u = k.pair_loops(v1, v2, cmb["pp"], nq=(12, 8))
    R1, R2, R3 = k.R_of(k.x, L1), k.R_of(k.y, L2), k.R_of(k.z, L3)
    n1, n2, n3 = (hiphi.field_norm(L, "kappa", f) for L, f in ((L1, "curl"), (L2, "lens"), (L3, "lens")))
    assert np.allclose(K, (n1 * n2 * Ku / (R1 * R2)).real, rtol=1e-13)
    assert np.isclose(Q, (n1 * n2 / n3 * S3u / (R1 * R2)).real, rtol=1e-13)
    t2 = k.T1(L1, L2, L3, cmb["pp"], nq=(10, 8))
    t2_ref = (n1 * n2 * n3 * k.T2loop(v1, v2, cmb["pp"], nq=(10, 8)) / (R1 * R2 * R3)).real
    assert np.isclose(t2, t2_ref, rtol=1e-13)
    # parity-odd curl T2 flips sign when L2 <-> L3 (reversed triangle orientation)
    t2_swap = k.T1(L1, L3, L2, cmb["pp"], nq=(10, 8))
    assert np.isclose(t2_swap, -t2, rtol=3e-2)
    # qmax: the same as passing the lens-mode grid explicitly
    qg = k.qgrid((8, 6), 2.0, 400.0)
    assert np.allclose(k.pair_kernels(L1, L2, L3, cmb["pp"], nq=(8, 6), qmax=400.0)[2],
                       k.pair_kernels(L1, L2, L3, cmb["pp"], q=qg)[2], rtol=1e-14)
    assert np.isclose(k.T1(L1, L2, L3, cmb["pp"], nq=(8, 6), qmax=400.0), k.T1(L1, L2, L3, cmb["pp"], q=qg), rtol=1e-14)
    assert np.max(np.hypot(*k.pair_kernels(L1, L2, L3, cmb["pp"], nq=(8, 6), qmax=400.0)[0].T)) < 400.0
    with pytest.raises(ValueError, match="qmin < qmax"):
        k.T1(L1, L2, L3, cmb["pp"], nq=(8, 6), qmax=1.0)
    # zero response (T curl at L=1) returns zeros
    rCurlT = hiphi.Reconstruction(exp, "T", curl=True, spec=cmb, Lmax=400)
    rT = hiphi.Reconstruction(exp, "T", spec=cmb, Lmax=400)
    kc = rCurlT.bispectrum(rT, rT, f2="grad", nr=32, nphi=24, resp=(rCurlT.response(), rT.response(), rT.response()))
    _, _, Kz, Qz = kc.pair_kernels(1, 200, 200, cmb["pp"], nq=(8, 6))
    assert np.all(Kz == 0.0) and Qz == 0.0
    assert kc.T1(1, 200, 200, cmb["pp"], nq=(8, 6)) == 0.0


def test_N2_M(cmb):
    """Second-order mean-squared power bias N2_M: positivity, Cauchy-Schwarz, lens x curl parity, zero-response
    handling, and Reconstruction / CrossReconstruction wrappers."""
    exp = hiphi.Experiment(delta_T=6.0, fwhm=1.4, lmin=30, lmax_T=300, lmax_P=300)
    rT = hiphi.Reconstruction(exp, "T", spec=cmb, Lmax=500, perp=False)
    rEB = hiphi.Reconstruction(exp, "EB", spec=cmb, Lmax=500, perp=False)
    rCurl = hiphi.Reconstruction(exp, "EB", curl=True, spec=cmb, Lmax=500, perp=False)
    rCurlT = hiphi.Reconstruction(exp, "T", curl=True, spec=cmb, Lmax=500, perp=False)
    Ls = [0, 150, 300]
    mT = rT.N2_M(Ls, f2="exact", nq=(16, 12), nr=48, nphi=32)
    mEB = rEB.N2_M(Ls, f2="exact", nq=(16, 12), nr=48, nphi=32)
    mO = rCurl.N2_M(Ls, f2="exact", nq=(16, 12), nr=48, nphi=32)
    assert mT[0] == 0.0 and mEB[0] == 0.0 and mO[0] == 0.0
    assert np.all(mT[1:] > 0) and np.all(mEB[1:] > 0) and np.all(mO[1:] > 0)
    # CrossReconstruction: T x EB obeys Cauchy-Schwarz; EB lens x EB curl vanishes by parity
    mX = rT.cross(rEB).N2_M(Ls, f2="exact", nq=(16, 12), nr=48, nphi=32)
    assert mX[0] == 0.0 and np.all(np.abs(mX[1:]) <= np.sqrt(mT[1:] * mEB[1:]) * (1 + 1e-12))
    mLO = rEB.cross(rCurl).N2_M([150, 300], f2="exact", nq=(16, 12), nr=48, nphi=32)
    assert np.all(np.abs(mLO) < 1e-12 * np.sqrt(mEB[1:] * mO[1:]))
    # the reflection symmetry of the kernels (half of the lens modes) changes nothing, for lensing-like and curl-like
    # estimators, the general complex kernels and an estimator of mixed parity (where the other half is computed)
    kE, kO = (r.bispectrum(f2="grad", nr=48, nphi=32) for r in (rEB, rCurl))
    kmix = hiphi.Reconstruction(exp, "EB", spec=cmb, Lmax=500, perp=False,
                                est=Estimator(rEB.est.terms + rCurl.est.terms, rEB.est.F)).bispectrum(f2="grad", nr=48,
                                                                                                      nphi=32)
    kcplx = rEB.bispectrum(f2="grad", nr=48, nphi=32)
    kcplx.real_fast = False
    for kk in (kE, kO, kmix, kcplx, rT.bispectrum(rEB, f2="grad", nr=48, nphi=32)):
        m_half, m_full = (kk.N2_Mu([150, 300], cmb["pp"], nq=(16, 12), mirror=mi) for mi in (True, False))
        assert np.allclose(m_half, m_full, rtol=1e-11, atol=1e-13 * np.abs(m_full).max())
    # T curl at L=1 has vanishing full-sky response -> 0
    mCT = rCurlT.N2_M([0, 1, 200], f2="grad", nq=(12, 8), nr=32, nphi=24)
    assert mCT[0] == 0.0 and mCT[1] == 0.0 and mCT[2] > 0
    # Validation
    k = rT.bispectrum(f2="grad", nr=32, nphi=24)
    with pytest.raises(ValueError, match="clpp"):
        k.N2_M([150], cmb["pp"][:100])
    with pytest.raises(ValueError, match="Lmax"):
        rT.N2_M([600], f2="grad", nq=(8, 6), nr=32, nphi=24)
    assert k.N2_Mu([300], cmb["pp"], nq=(8, 6), qmax=140)[0] == 0
    # the default lens modes run to max(2 lmax, lmax + 2000) (2 lmax is 5-20% low at this lmax), and clpp and the
    # response spectra must reach what is used
    with pytest.raises(ValueError, match="default qmax"):
        k.N2_M([300], cmb["pp"][:601], nq=(8, 6))
    assert np.allclose(rEB.N2_M([150], f2="grad", nq=(16, 12), nr=48, nphi=32),
                       rEB.N2_M([150], f2="grad", nq=(16, 12), nr=48, nphi=32, qmax=2300), rtol=1e-12)
    kshort = FlatKernels(rT.est, Ctot=rT.Ctot, Cresp=rT.Cresp[:rT.lmax + 1], nr=32, nphi=24)
    with pytest.raises(ValueError, match="response spectra"):
        kshort.N2_M([150], cmb["pp"], nq=(8, 6))
    # the loop kernels refuse lens modes beyond clpp, and ambiguous lens-mode arguments
    v1, v2, _ = k.vectors(150, 120, 200)
    with pytest.raises(ValueError, match="clpp ends"):
        k.pair_loops(v1, v2, cmb["pp"][:300], nq=(8, 6))
    with pytest.raises(ValueError, match="clpp ends"):
        k.T2loop(v1, v2, cmb["pp"][:300], nq=(8, 6))
    with pytest.raises(ValueError, match="not both"):
        k.T2loop(v1, v2, cmb["pp"], q=k.qgrid((8, 6)), qmax=300.0)
    # only R takes arrays of multipoles
    with pytest.raises(ValueError, match="scalars"):
        k.S(150, np.array([120, 130]), np.array([200, 190]))
    with pytest.raises(ValueError, match="finite"):
        k.T0(150, float("nan"), 200)


def test_custom_estimator_field(cmb):
    """A custom estimator (est=, no field of its own) is normalized by the reconstruction's field in the bispectrum
    kernels and N2_M, as in N0, N1 and N2; CrossReconstruction.bispectrum."""
    exp = hiphi.Experiment(delta_T=6.0, fwhm=1.4, lmin=30, lmax_T=200, lmax_P=200)
    for curl in (False, True):
        r = hiphi.Reconstruction(exp, "EB", spec=cmb, Lmax=300, curl=curl, perp=False)
        r0 = hiphi.Reconstruction(exp, "EB", spec=cmb, Lmax=300, est=Estimator(r.est.terms, r.est.F), curl=curl,
                                  perp=False)
        kw = dict(f2="grad", nr=32, nphi=24)
        assert np.allclose(r0.N2_M([120], nq=(8, 6), **kw), r.N2_M([120], nq=(8, 6), **kw), rtol=1e-12)
        assert np.isclose(r0.bispectrum(**kw).R(200, 150, 180), r.bispectrum(**kw).R(200, 150, 180), rtol=1e-12)
    rT = hiphi.Reconstruction(exp, "T", spec=cmb, Lmax=300, perp=False)
    kx = rT.cross(r).bispectrum(f2="grad", nr=32, nphi=24)
    assert kx.x is rT.est and kx.y is r.est and kx.z is r.est


def test_N2_M_brute(cmb):
    """N2_Mu (partition of unity on the log-polar grid) against a plain Cartesian sum of (1/2)|R2u|^2 C C."""
    from hiphi.flatsky.bispectrum import _interp
    exp = hiphi.Experiment(delta_T=6.0, fwhm=1.4, lmin=30, lmax_T=200, lmax_P=200)
    pp = cmb["pp"]
    for fields, curl in (("T", False), ("EB", True)):
        k = hiphi.Reconstruction(exp, fields, curl=curl, spec=cmb, Lmax=400, perp=False).bispectrum(f2="grad", nr=32,
                                                                                                     nphi=24)
        L = 120.0
        Lv = np.array([L + k.shift, 0.0])
        h, qm = 2.0, 400.0
        g = np.arange(-qm + h / 2, qm, h)
        q = np.stack(np.meshgrid(g, g, indexing="ij"), -1).reshape(-1, 2)
        qn = np.hypot(*q.T)
        q, qn = q[qn < qm], qn[qn < qm]
        d = np.hypot(Lv[0] - q[:, 0], q[:, 1])
        keep = (qn >= 2) & (d >= 2) & (d <= qm)
        q, qn, d = q[keep], qn[keep], d[keep]
        brute = 0.5 * np.sum(np.abs(k.R2u(Lv, q)) ** 2 * _interp(pp, qn - k.shift) * _interp(pp, d - k.shift)) * h * h \
            / (2 * np.pi) ** 2
        assert np.isclose(k.N2_Mu([L], pp, qmax=qm)[0], brute, rtol=3e-3), fields


@pytest.mark.parametrize("case", ["T", "EB_curl_perp", "TEB_three", "amp_rot"])
def test_real_fast_path_matches_complex(cmb, case):
    """The real TEB-basis kernels agree with the general complex spin-basis kernels (FlatKernels.real_fast = False)."""
    exp = hiphi.Experiment(delta_T=6.0, fwhm=1.4, lmin=30, lmax_T=300, lmax_P=350)
    mk = lambda f, **kw: hiphi.Reconstruction(exp, f, spec=cmb, Lmax=600, **kw)
    if case == "T":
        recs = (mk("T", perp=False),)
    elif case == "EB_curl_perp":
        recs = (mk("EB", curl=True), mk("EB"))
    elif case == "TEB_three":
        recs = (mk("TEB"), mk("EB", curl=True), mk("T"))
    else:
        recs = (mk("TEB", field="amp"), mk("EB", field="rot"))
    k = recs[0].bispectrum(*recs[1:], f2="exact", nr=40, nphi=28)
    L1, L2, L3 = 220.0, 170.0, 260.0
    v1, v2, v3 = k.vectors(L1, L2, L3)
    pp = cmb["pp"]
    pts = np.random.default_rng(0).normal(size=(3, 40, 2)) * 120

    def run():
        _, _, Ku, S3u = k.pair_loops(v1, v2, pp, nq=(8, 6))
        return np.concatenate([np.atleast_1d(np.asarray(z, complex)).ravel() for z in (
            k.R2u(v1, -v2, -v3), k.R2u(v1, -v2, -v3, kinds=("curl", "lens")), k.Su(v1, v2), k.Su(v1, v2, "curl"),
            k.T0u(v1, v2), Ku, S3u, k.T2loop(v1, v2, pp, nq=(6, 4)), k.N2_Mu([150.0], pp, nq=(8, 6)),
            k.R(L1, np.array([150.0, 200.0]), np.array([200.0, 250.0])), k.response([100.0, 300.0]),
            *k._ring_values(k.vectors(L1, L2, L3), *pts, True))])

    fast = run()
    assert any(v[1] is not None for v in k._spec_real_cache.values())        # the fast path was taken
    assert all(v[1] is not None for v in k._est_real_cache.values()) and k._est_real_cache
    try:
        k.real_fast = False
        k._spec_real_cache.clear()
        ref = run()
    finally:
        k.real_fast = True
    sc = np.abs(ref)
    assert np.all(np.abs(fast - ref) <= 1e-10 * sc + 1e-12 * sc.max()), np.max(np.abs(fast - ref) / (sc + 1e-300))


def test_real_fast_edge_cases(cmb):
    """Regression tests for real_fast equivalence: different E/B multipole cuts with edge != 1, block-decoupled
    parity check (TT scale does not hide EB), decoupled T vs B leg tolerance, and non-lensing pair_loops kinds."""
    from hiphi.estimators import Estimator, Leg, Term, inverse_filter
    from hiphi.flatsky.bispectrum import FlatKernels
    lmax = 200
    exp = hiphi.Experiment(delta_T=6.0, fwhm=1.4, lmin=30, lmax_T=lmax, lmax_P=lmax)
    NT, NP = exp.noise(lmax)
    Ctot, Cresp, Cperp = hiphi.spectra.matrices(cmb, lmax, NT, NP, perp=True)
    Cresp_long = hiphi.spectra.matrices(cmb, 1000)[1]
    gg = cmb["gradgrad"][:1001]

    def check_match(k, expect_fast):
        v1, v2, v3 = k.vectors(120.0, 100.0, 140.0)

        def ev():
            _, _, Ku, S3u = k.pair_loops(v1, v2, cmb["pp"], nq=(4, 4))
            return np.concatenate([np.atleast_1d(np.asarray(z, complex)).ravel() for z in (
                k.response(v1), k.R2u(v1, -v2, -v3), k.Su(v1, v2), k.T0u(v1, v2), Ku, S3u)])
        k.real_fast = True
        k._spec_real_cache.clear()
        k._est_real_cache.clear()
        fast = ev()
        took_fast = (any(v[1] is not None for v in k._spec_real_cache.values())
                     and any(v[1] is not None for v in k._est_real_cache.values()))
        assert took_fast == expect_fast
        k.real_fast = False
        k._spec_real_cache.clear()
        ref = ev()
        k.real_fast = True
        sc = np.abs(ref)
        assert np.all(np.abs(fast - ref) <= 1e-11 * sc + 1e-12 * max(float(sc.max()), 1e-300))

    # 1. Different E and B cuts in the same leg with edge != 1 (both polar edge=2 and grid="cart")
    F_eb = inverse_filter(Ctot, 30, lmax, lmax, joint=False)
    F_eb[:80, 2, 2] = 0.0
    F_eb[151:, 2, 2] = 0.0
    est_eb = hiphi.lensing(lmax, Cresp, F_eb, "EB", Lmax=400)
    check_match(FlatKernels(est_eb, Ctot=Ctot, Cresp=Cresp_long, Cperp=Cperp, gradgrad=gg, nr=24, nphi=16, edge=2.0),
                expect_fast=True)
    check_match(FlatKernels(est_eb, Ctot=Ctot, Cresp=Cresp_long, Cperp=Cperp, gradgrad=gg, grid="cart", dl=6.0),
                expect_fast=True)

    # 2. Small EB in Ctot when TT is huge: must fall back to complex instead of dropping EB
    Ctot_eb = Ctot.copy()
    Ctot_eb[:, 0, 0] *= 1e6
    Ctot_eb[:, 1, 2] = Ctot_eb[:, 2, 1] = 1e-16 * Ctot_eb[:, 0, 0]
    rEB = hiphi.Reconstruction(exp, "EB", spec=cmb, Lmax=400)
    check_match(FlatKernels(rEB.est, Ctot=Ctot_eb, Cresp=Cresp_long, Cperp=Cperp, gradgrad=gg, nr=24, nphi=16),
                expect_fast=False)

    # 3. Decoupled T vs B leg tolerance under extreme dynamic range
    wt = np.zeros(lmax + 1); wt[30:180] = 1.0
    wb = np.zeros(lmax + 1); wb[30:180] = 1e-15
    F_id = np.zeros((lmax + 1, 3, 3)); F_id[30:180, 0, 0] = F_id[30:180, 2, 2] = 1.0
    est_dyn = Estimator([Term(Leg(0, {0: wt, 2: 1j * wb, -2: -1j * wb}),
                              Leg(0, {0: wt, 2: 1j * wb, -2: -1j * wb}), np.ones(401))], F_id, field="lens")
    Ctot_bigB = Ctot.copy()
    Ctot_bigB[:, 2, 2] *= 1e30
    check_match(FlatKernels(est_dyn, Ctot=Ctot_bigB, Cresp=Cresp_long, gradgrad=gg, nr=24, nphi=16), expect_fast=True)

    # 4. Non-lensing pair_loops kinds in real_fast vs complex
    rTEB = hiphi.Reconstruction(exp, "TEB", spec=cmb, Lmax=400)
    k = rTEB.bispectrum(rEB, f2="exact", nr=24, nphi=16)
    v1, v2, _ = k.vectors(120.0, 100.0, 140.0)
    for kinds in (("amp", "rot"), ("tau", "src")):
        k.real_fast = True
        k._spec_real_cache.clear()
        _, _, Kf, Sf = k.pair_loops(v1, v2, cmb["pp"], nq=(4, 4), kinds=kinds)
        k.real_fast = False
        k._spec_real_cache.clear()
        _, _, Kc, Sc = k.pair_loops(v1, v2, cmb["pp"], nq=(4, 4), kinds=kinds)
        k.real_fast = True
        assert np.allclose(Kf, Kc, rtol=1e-12, atol=1e-14 * max(float(np.abs(Kc).max()), 1e-300))
        assert np.isclose(Sf, Sc, rtol=1e-12, atol=1e-14 * max(abs(Sc), 1e-300))


@pytest.mark.medium
@pytest.mark.parametrize("fields", ["T", "EB"])
def test_rings(cmb, fields):
    """Rings of three lens-induced covariances against a plain quasi-Monte Carlo integral of the building blocks G, f and f2, written out for
    each placement of the second-order link, and another order of the triangle."""
    exp = hiphi.Experiment(delta_T=6.0, fwhm=1.4, lmin=30, lmax_T=300, lmax_P=300)
    rec = hiphi.Reconstruction(exp, fields, spec=cmb, Lmax=400)
    k, pp, tri = rec.bispectrum(), np.asarray(cmb["pp"]), (200, 150, 250)
    q0, qmax = 40.0, 500.0
    B = lambda a, b, c: 1e-3 * (1 + (a + b + c) / 300.0) ** -3
    val, err = k.rings(*tri, pp, B, qmin=q0, qmax=qmax)
    perm, e2 = k.rings(250, 150, 200, pp, B, qmin=q0, qmax=qmax, seed=1)
    assert np.all(np.abs(val - perm) < 5 * np.hypot(err, e2)) and err[0] < 0.03 * abs(val[0])
    b32, e32 = k.rings(*tri, 0 * pp, B, qmin=q0, qmax=qmax)                 # the bispectrum term alone
    assert b32[0] == 0 and abs(b32[1] - val[1]) < 5 * np.hypot(e32[1], err[1]) and e32[1] < 0.15 * abs(b32[1])

    vec = lambda r, a: np.stack([r * np.cos(2 * np.pi * a), r * np.sin(2 * np.pi * a)], -1)
    C = lambda x: np.interp(np.hypot(*x.T) - k.shift, np.arange(len(pp)), pp)
    rm, v = k._rmax() + k.edge, k.vectors(*tri)
    ref = []
    for seed in range(12):
        u = qmc.Sobol(6, seed=seed).random(2 ** 15)
        r1, q1, p1 = rm * u[:, 0], q0 * (qmax / q0) ** u[:, 2], q0 * (qmax / q0) ** u[:, 4]
        l1, q, p = vec(r1, u[:, 1]), vec(q1, u[:, 3]), vec(p1, u[:, 5])
        w = 8 * rm * r1 / (2 * np.pi) * (q1 * p1 * np.log(qmax / q0) / (2 * np.pi)) ** 2
        tot = np.zeros(2)
        for i in range(3):
            a, b, c = v[i], v[(i + 1) % 3], v[(i + 2) % 3]
            l2 = q - (a - l1)
            l3 = p - (b - l2)
            x = l1, a - l1, l2, b - l2, l3, c - l3
            ok = np.all([np.hypot(*y.T) < rm for y in x], 0)
            x1, x2, x3, x4, x5, x6 = (y[ok] for y in x)
            open_ = k.G(k.x, x1, x2) @ k.f(x2, x3) @ k.G(k.x, x3, x4) @ k.f(x4, x5) @ k.G(k.x, x5, x6)
            tot[0] += np.sum((w * C(q) * C(p))[ok] * np.einsum("nab,nba->n", open_, k.f2(x6, x1, -q[ok], -p[ok])).real)
            if i == 0:
                m = np.array([q1[ok], p1[ok], np.hypot(*(q + p)[ok].T)])
                b3 = np.where((m[2] > q0) & (m[2] < qmax), B(*(m - 0.5)) / np.prod((m ** 2 - 0.25) / 2, axis=0), 0)
                tot[1] += np.sum(w[ok] * b3 * np.einsum("nab,nba->n", open_, k.f(x6, x1)).real)
        ref.append(tot / len(u) * np.prod([L * (L + 1) / 2 / k.R_of(k.x, L).real for L in tri]))
    m, sd = np.mean(ref, 0), np.std(ref, 0, ddof=1) / 12 ** 0.5
    assert np.all(np.abs(m - val) < 5 * np.hypot(sd, err)) and np.all(sd < [0.1 * abs(val[0]), 0.2 * abs(val[1])]), (m / val, sd / val, err / val)


def test_loop_grid_and_short_spectra(cmb):
    """The normalized loop kernels use the coarser loop grid by default (explicit nr, nphi: that grid throughout), and
    S3u warns when the response spectra stop short."""
    exp = hiphi.Experiment(delta_T=5.0, fwhm=1.4, lmin=2, lmax_T=300, lmax_P=300)
    r = hiphi.Reconstruction(exp, "T", spec=cmb)
    k, f, c = r.bispectrum(), r.bispectrum(nr=384, nphi=256), r.bispectrum(nr=128, nphi=96)
    tri, nq = (100, 150, 200), (16, 12)
    q = [kk.pair_kernels(*tri, r.clpp, nq=nq)[3] for kk in (k, f, c)]
    assert q[0] == pytest.approx(q[2], rel=1e-12) and q[0] == pytest.approx(q[1], rel=5e-3) and q[0] != q[1]
    t = [kk.T1(*tri, r.clpp, nq=nq) for kk in (k, f, c)]
    assert t[0] == pytest.approx(t[2], rel=1e-12) and t[0] == pytest.approx(t[1], rel=2e-2)
    n = [kk.N2_M([50, 200], r.clpp, nq=nq) for kk in (k, f, c)]
    assert np.allclose(n[0], n[2], rtol=1e-12) and np.allclose(n[0], n[1], rtol=5e-3)
    assert k.R(*tri) == pytest.approx(f.R(*tri), rel=1e-12)
    # R after a loop kernel still uses the fine-grid response
    k.real_fast = False
    assert k.pair_kernels(*tri, r.clpp, nq=nq)[3] == pytest.approx(q[0], rel=1e-10)
    ls = slice(0, 451)
    short = hiphi.flatsky.bispectrum.FlatKernels(r.est, Ctot=r.Ctot, Cresp=hiphi.spectra.matrices(cmb, 1500)[1][ls])
    with pytest.warns(UserWarning, match="response spectra end at 450 < 5"):
        short.pair_kernels(250, 200, 300, r.clpp, nq=(4, 4))
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        short.pair_kernels(150, 150, 140, r.clpp, nq=(4, 4))
    with pytest.raises(ValueError, match="response spectra end at 450"):
        short.rings(150, 150, 150, r.clpp, qmax=500, n=2 ** 10, nrep=2)


def test_resp_normalization_terms_and_n32m(cmb):
    """Passing resp=rec.response() keeps unit lensing normalization in terms() and does not mix loop-grid response with
    resp in N32_M()."""
    exp = hiphi.Experiment(delta_T=6.0, fwhm=1.4, lmin=30, lmax_T=200, lmax_P=200)
    rec = hiphi.Reconstruction(exp, "EB", Lmax=250, spec=cmb)
    B = lambda a, b, c: np.full(np.shape(a), 1e-12)
    kt = dict(nq=(8, 6), nq_T1=(8, 6), n_rings=0)             # (coarse loops: only the signal is checked)
    k_grid = rec.bispectrum()
    k_resp = rec.bispectrum(resp=rec.response())
    t_resp = k_resp.terms(10, 10, 10, rec.clpp, bispectrum=B, **kt)
    assert np.isclose(t_resp["signal"], 1e-12, rtol=1e-12)
    m_grid = k_grid.N32_M([10, 30, 100], B, nq=(12, 8))
    m_resp = k_resp.N32_M([10, 30, 100], B, nq=(12, 8))
    R_full = rec.response()[[10, 30, 100]].real
    R_loop = np.array([k_grid._loops().R_of(rec.est, L).real for L in (10, 30, 100)])
    # Only the second-order leg m_x(L) changes by R_loop / R_full (linear leg rx / R_full == 1 identically)
    assert np.allclose(m_resp / m_grid, R_loop / R_full, rtol=1e-10)
    # Same consistency for a field=None estimator normalized by its lensing response
    import copy
    est_none = copy.copy(rec.est)
    est_none.field = None
    k_ng = hiphi.flatsky.FlatKernels(est_none, Ctot=rec.Ctot, Cresp=rec._n2_resp(), Cperp=rec.Cperp, Clen=rec.Clen)
    k_nr = hiphi.flatsky.FlatKernels(est_none, Ctot=rec.Ctot, Cresp=rec._n2_resp(), Cperp=rec.Cperp, Clen=rec.Clen, resp=rec.response())
    assert np.isclose(k_nr.terms(10, 10, 10, rec.clpp, bispectrum=B, norm="phi", bnorm="phi", **kt)["signal"], 1e-12, rtol=1e-12)
    with pytest.raises(ValueError, match="norm"):
        k_nr.terms(10, 10, 10, rec.clpp, bnorm="bad", **kt)
    with pytest.raises(ValueError, match="norm"):
        k_nr.rings(10, 10, 10, rec.clpp, bnorm="bad", n=2 ** 6, nrep=2)
    with pytest.raises(ValueError, match="shape"):
        k_nr.terms(10, 10, 10, rec.clpp, tracers=[rec.clpp], bispectrum=lambda a, b, c: 1.0, **kt)
    assert np.isclose(k_nr.terms(10, 10, 10, rec.clpp, bispectrum=lambda a, b, c: [1e-12] * len(a),
                                 norm="phi", bnorm="phi", **kt)["signal"], 1e-12, rtol=1e-12)
    assert np.allclose(k_nr.N32_M([10, 30, 100], B, norm="phi", nq=(12, 8))
                       / k_ng.N32_M([10, 30, 100], B, norm="phi", nq=(12, 8)), R_loop / R_full, rtol=1e-10)
    # FlatKernels.N1 validates Ls, handles empty Ls and zeros L < lmin_L consistently with N2_M
    assert len(k_grid.N1([], rec.clpp)) == 0
    n1_0 = k_grid.N1([0, 100], rec.clpp, nq=(8, 6))
    assert n1_0[0] == 0.0 and np.isfinite(n1_0[1])
    with pytest.raises(ValueError):
        k_grid.N1([-1], rec.clpp)
    with pytest.raises(ValueError):
        k_grid.N1(np.array([[10, 20]]), rec.clpp)


def test_grid_options(kern):
    """Options of the other kind of grid are errors, not ignored."""
    rec, _ = kern
    with pytest.raises(ValueError):
        rec.bispectrum(dl=10)
    with pytest.raises(ValueError):
        rec.bispectrum(grid="cart", nr=64)


def test_n1_is_pair_loop(kern):
    """N1 from half of the lens modes against the sum of pair_loops over all of them."""
    rec, _ = kern
    for curl in (False, True):
        r = hiphi.Reconstruction(rec.exp, "TEB", curl=curl, spec=rec.spec)
        k = r.bispectrum(nr=96, nphi=64)
        a = k.N1([200], r.clpp, field="curl" if curl else "lens", nq=(12, 12), norm="phi")[0]
        L = np.array([200 + k.shift, 0.0])
        qv, wq, Ku, _ = k.pair_loops(L, -L, r.clpp, nq=(12, 12), kinds=(("curl",) * 2 if curl else ("lens",) * 2))
        c = np.interp(np.hypot(*qv.T) - k.shift, np.arange(len(r.clpp)), r.clpp)
        assert abs(a) > 0 and np.isclose(a, (np.sum(wq * Ku * c) * abs(k._mean_norm(0, k.x, 200, "phi")) ** 2).real, rtol=1e-9)


def test_mirrored_zero_probe():
    """_mirrored does not assume +conj when the probe modes are all zero."""
    from hiphi.flatsky.bispectrum import FlatKernels
    qv = np.array([[r * np.cos(a), r * np.sin(a)] for r in (10.0, 20.0) for a in (np.arange(8) + 0.5) * 2 * np.pi / 8])
    mspec = FlatKernels._mirror_spec((2, 8), len(qv), True)
    up, _, probe = mspec
    probe_angles = {round(np.arctan2(abs(y), x), 6) for x, y in qv[up[probe]]}
    # odd in qy (r[mir] == -conj(r[up])), zero on every probe angle
    kernel = lambda q: np.array([0.0 if round(np.arctan2(abs(y), x), 6) in probe_angles else y for x, y in q], complex)
    got = FlatKernels._mirrored(kernel, qv, mspec)
    assert np.allclose(got, kernel(qv))
    assert np.all(FlatKernels._mirrored(lambda q: np.zeros(len(q), complex), qv, mspec) == 0)


def test_without_camb():
    """The flat-sky C kernels for simple spectra, as the other tests of them need CAMB, which the tests of the wheels do not have:
    the rings of N2 and N^(3/2) against direct sums, and N1 from the pair loops against the full sky."""
    l = np.arange(1501.0)
    C = 1e3 / (l + 10) ** 2 * np.exp(-(l / 800) ** 2)
    spec = {f"{a}_{b}": f * C for a in ("len", "grad", "unl") for b, f in (("TT", 1), ("EE", 0.03), ("BB", 0.001 * (a == "len")), ("TE", 0.05))}
    spec["pp"] = 1e-7 / (l + 1) ** 4
    rec = hiphi.Reconstruction(hiphi.Experiment(30.0, 5.0, lmin=10, lmax_T=300, lmax_P=300), "EB", spec=spec, Lmax=300)
    q = np.array([120.0, 70.0])
    m = hiphi.FlatN2(rec.est, rec.est, rec.Cresp, spec["pp"], dl=40.0, qmax=900.0)
    assert np.isclose(m.ring(100, q), m.ring_direct(100, q), rtol=1e-11)
    m = hiphi.FlatN32(rec.est, rec.est, rec.Cresp, lambda *L: np.prod([(x + 1) ** -3.0 for x in L], axis=0), bnorm="phi", dl=60.0,
                      qmax=700.0)
    assert np.allclose((m.ring32(100, q), m.ring_P(100, q)), m.pair_direct(100, q), rtol=1e-10, atol=0)
    assert np.allclose(rec.bispectrum().N1([100, 250], spec["pp"]), rec.N1()[[100, 250]], rtol=5e-3, atol=0)
