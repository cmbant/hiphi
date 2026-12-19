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


def test_review_bugfixes_and_c_rounding(cmb):
    """Regression tests for resp= parsing, _check_L with resp, zero response handling, pair_loops S3 with
    non-lensing kinds, y-z compatibility check, R_of sharing, and C-kernel rounding identity vs NumPy."""
    exp = qb.Experiment(delta_T=6.0, fwhm=1.4, lmin=30, lmax_T=300, lmax_P=300)
    rT = qb.Reconstruction(exp, "T", spec=cmb, Lmax=300, perp=True)
    rEB = qb.Reconstruction(exp, "EB", spec=cmb, Lmax=400, perp=True)
    rTEB = qb.Reconstruction(exp, "TEB", spec=cmb, Lmax=500, perp=True)
    rCurl = qb.Reconstruction(exp, "EB", field="curl", spec=cmb, Lmax=300, perp=True)

    # 1. resp=(Rx, None, None), unequal-length (Rx, Ry, Rz), and length-3 1D array
    k1 = rT.bispectrum(rEB, rTEB, nr=32, nphi=24, f2="grad", resp=(rT.response(), None, None))
    assert k1.resp[0] is not None and k1.resp[1] is None and k1.resp[2] is None
    assert np.isfinite(k1.T0(200, 150, 250))
    k2 = rT.bispectrum(rEB, rTEB, nr=32, nphi=24, f2="grad", resp=(rT.response(), rEB.response(), rTEB.response()))
    assert [len(r) for r in k2.resp] == [301, 401, 501]
    k3 = rT.bispectrum(nr=32, nphi=24, f2="grad", resp=np.array([0.0, 1.0, 2.0]))
    assert all(isinstance(r, np.ndarray) and len(r) == 3 for r in k3.resp)

    # 2. _check_L enforces estimator Lmax even when resp is longer
    r_short = qb.Reconstruction(exp, "T", spec=cmb, Lmax=150, perp=True)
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
    rCurlT = qb.Reconstruction(exp, "T", field="curl", spec=cmb, Lmax=300)
    assert rCurlT.response()[1] == 0 and rCurl.response()[1] != 0
    kc = rCurlT.bispectrum(nr=32, nphi=24, f2="grad", resp=rCurlT.response())
    assert kc.R(1, 200, 200) == 0.0 and kc.S(1, 200, 200, field="curl") == 0.0 and kc.T0(1, 200, 200) == 0.0

    # 5. y-z compatibility checked when self.lmax < min(y.lmax, z.lmax)
    NT_a = qb.spectra.white_noise(6.0, 1.4, 200)
    NT_b = NT_a.copy()
    NT_b[101:] *= 5.0
    r_lo = qb.Reconstruction(qb.Experiment(6.0, 1.4, lmin=30, lmax_T=100, lmax_P=100, N_T=NT_a[:101]),
                             "T", spec=cmb, perp=False)
    r_ya = qb.Reconstruction(qb.Experiment(6.0, 1.4, lmin=30, lmax_T=200, lmax_P=200, N_T=NT_a),
                             "T", spec=cmb, perp=False)
    r_zb = qb.Reconstruction(qb.Experiment(6.0, 1.4, lmin=30, lmax_T=200, lmax_P=200, N_T=NT_b),
                             "T", spec=cmb, perp=False)
    with pytest.raises(ValueError, match="covariance"):
        r_lo.bispectrum(r_ya, r_zb, nr=32, nphi=24, f2="grad")

    # 6. Shared Estimator identity & R_of caching for rec.bispectrum()
    kd = rT.bispectrum(nr=32, nphi=24, f2="grad")
    assert kd.x is kd.y is kd.z
    kd.T0(200, 200, 200)
    assert len(kd._Rc) == 1

    # 7. C kernels match direct NumPy reference to rounding (exact f2 + Cperp + 3 distinct estimators)
    f2_mode = "exact" if "gradgrad" in cmb else "grad"
    km = rCurl.bispectrum(rEB, rTEB, nr=20, nphi=16, f2=f2_mode)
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
