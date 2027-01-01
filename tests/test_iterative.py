"""Partially delensed spectra (spectra.CambLensing) and the iterated N0 (iterative_N0).  Against plancklens
(n0s.get_N0_iter, which uses lensed rather than lensed-gradient spectra in the response) the iterated N0 agrees to
1e-4 with the same response spectra (checked separately; plancklens is not a requirement)."""
import numpy as np
import pytest

import hiphi
from hiphi import spectra

pytest.importorskip("camb")


@pytest.mark.slow
def test_iterative_N0():
    c = spectra.CambLensing(3500)
    s0 = c.spectra(gradgrad=False)
    s1 = c.spectra(clpp_res=s0["pp"], gradgrad=False)        # residual = full lensing: the lensed spectra again
    for k in ("len_TT", "len_EE", "len_BB", "grad_TT", "grad_EE"):
        assert np.abs(s1[k][2:3000] / s0[k][2:3000] - 1).max() < 1e-10
    s2 = c.spectra(clpp_res=np.zeros(4001), gradgrad=False)   # delensed to L = 4000: B modes nearly gone
    assert s2["len_BB"][100] < 0.02 * s0["len_BB"][100]
    exp = hiphi.Experiment(delta_T=1.0, fwhm=1.0, lmin=30, lmax_T=1000, lmax_P=1000)
    N0s, rec = hiphi.iterative_N0(exp, "EB", n_iter=2, camb=c)
    plain = hiphi.Reconstruction(exp, "EB", spec=s0).N0()
    L = np.arange(2, 2001)
    assert np.abs(N0s[0][L] / plain[L] - 1).max() < 1e-12
    Li = np.arange(2, 1801)                                      # (not the band edge L -> 2 lmax)
    r = [n[Li].real / N0s[0][Li].real for n in N0s]
    assert np.all(r[1] < 1) and np.all(r[2] <= r[1] + 1e-12) and r[2][:100].max() < 0.7
    assert "pp_res" in rec.spec and np.all(rec.spec["pp_res"][2:2001] < s0["pp"][2:2001])
    # MAPLensing.forecast: the IterativeLensing model with the solver's Lmax for the outputs and the delensing
    from hiphi.iterative import CurvedPixelNoise, MAPLensing
    mp = MAPLensing(exp, "EB", spec=s0, Lmax=600, sky="flat", n=64, box=np.radians(5.0))
    it = mp.forecast(n_iter=1, camb=c)
    assert it.Lmax == it.Lmax_delens == 600 and len(it.W) == 601 and np.all((it.W[2:] > 0) & (it.W[2:] < 1))
    # the response the solver should have: larger than the W of the forecast, without E above lmax_unl and lenses above Lmax
    W = mp.expected_response(n_iter=2, camb=c)
    W0 = mp.forecast(n_iter=2, camb=c).W
    assert len(W) == 601 and np.all(W[2:] > W0[2:]) and np.all(W[2:] < 1) and W[600] > 1.05 * W0[600]
    assert np.array_equal(W, hiphi.IterativeLensing(exp, "EB", n_iter=2, camb=c, Lmax=600, Lmax_delens=600,
                                                    solver_lmax_unl=mp.lmax_unl).W)
    assert np.all(it.spec["pp_res"][601:] > 0)                   # (forecast: with the lenses above Lmax)
    # with a band that leaves nothing out it is the forecast
    a, b = (hiphi.IterativeLensing(exp, "EB", n_iter=1, camb=c, Lmax=600, Lmax_delens=3500, solver_lmax_unl=lu).W
            for lu in (None, 3500))
    assert np.allclose(a, b, rtol=0.01, atol=1e-6)               # (B modes from CAMB and to first order)
    # the residual B modes: E to solver_lmax_unl by the residual lenses, unmeasured E by the reconstructed ones
    from hiphi.iterative.meanfield import _ScatterEB
    it = hiphi.IterativeLensing(exp, "EB", n_iter=1, camb=c, Lmax=600, Lmax_delens=600, solver_lmax_unl=1500)
    assert not np.any(it.spec["pp_res"][601:])
    K, EE, pp = _ScatterEB(1000, 1500, 600), s0["unl_EE"][:1501].copy(), s0["pp"][:601].copy()
    EE[:2] = pp[:2] = 0
    N = np.full(1501, np.inf)
    N[30:1001] = exp.noise(1000)[1][30:1001]
    a, BB = K.lenses(pp * it.W), 0.0                             # (and E measured by the B modes, inverse noise s)
    for _ in range(40):
        s = K.adjoint(np.where(np.isfinite(N[:1001]), 1 / (N[:1001] + BB), 0.0), a)
        BB = K.forward(EE, K.lenses(pp * (1 - it.W))) + K.forward(EE / (1 + EE * (1 / N + s)), a)
    assert (EE * s)[1050] > 0.1 > (EE * s)[1400]
    # their response adds to that of the data
    plain = hiphi.IterativeLensing(exp, "EB", n_iter=1, camb=c, Lmax=600, Lmax_delens=600)
    spec, R = it._unres.solver_band(it.spec, pp * it.W, pp * (1 - it.W))
    assert np.allclose(spec["len_BB"][2:1001], BB[2:1001], rtol=1e-6, atol=0)
    r = R[2:601] * plain.N0(norm="phi")[2:601].real
    assert np.all(r > 0) and r[400] > 0.05 and r[20] < 0.02, (r[20], r[400])
    assert np.allclose(it.spec["len_BB"][2:1001], BB[2:1001], rtol=1e-6, atol=0)
    short = spectra.CambLensing(1400)
    with pytest.raises(ValueError, match="solver_lmax_unl"):
        hiphi.IterativeLensing(exp, "EB", n_iter=1, camb=short, Lmax=600, Lmax_delens=600, solver_lmax_unl=1500)
    with pytest.raises(ValueError, match="unresolved_E"):
        hiphi.IterativeLensing(exp, "EB", camb=c, unresolved_E=False, solver_lmax_unl=1500)
    noise = CurvedPixelNoise.healpix(8, 16, ninv_T=np.full(768, 1e3), fields="T")
    with pytest.raises(ValueError, match="Experiment"):
        MAPLensing(spec=s0, Lmax=16, lmax_unl=20, noise=noise, mf="none").forecast()


@pytest.mark.slow
def test_iterative_N1():
    """IterativeLensing.N1: residual-lens N1 below the quadratic-estimator N1, the matrix (derivative with respect
    to the full C^phiphi at fixed W) contracts to the N1, and N1(clpp=..., flat=True) of Reconstruction."""
    import warnings
    c = spectra.CambLensing(3500)
    exp = hiphi.Experiment(delta_T=1.0, fwhm=1.0, lmin=30, lmax_T=800, lmax_P=800)
    it = hiphi.IterativeLensing(exp, "EB", n_iter=2, camb=c, Lmax=1000)
    Ld = it.Lmax_delens                                     # the delensing reconstructions go to 2 lmax = 1600
    assert Ld == 1600 and len(it.N0()) == 1001 and len(it.W) == Ld + 1
    assert np.all(it.clpp_res[Ld + 1:] == it.clpp[Ld + 1:]) and np.all(it.clpp_res[2:Ld + 1] < it.clpp[2:Ld + 1])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)        # small-lmax truncation warning of the flat N1
        n1, mat = it.N1(matrix=True, flat=True, beta_max=np.radians(16), rk=np.radians(12))
        qe = it.steps[0].N1(flat=True, beta_max=np.radians(16), rk=np.radians(12)).real
        full = it.N1(lenses="full", flat=True, beta_max=np.radians(16), rk=np.radians(12)).real
    assert np.allclose(it.N1(step=0, flat=True, beta_max=np.radians(16), rk=np.radians(12)).real, qe[:1001])
    L = np.arange(30, 1001)
    assert np.allclose(mat @ it.clpp[:mat.shape[1]], n1, rtol=1e-10, atol=1e-12 * np.abs(n1).max())
    assert np.all(n1[L].real < full[L]) and np.all(n1[L].real < qe[L])
    # N2: step 0 is the quadratic estimator's; the last step has the residual lenses in every spectrum and in the ring
    kw = dict(dl=25.0, nq=(16, 8))
    rec = hiphi.Reconstruction(exp, "EB", spec=c.spectra(), Lmax=1000)
    assert np.allclose(it.N2([100, 500], step=0, **kw), rec.N2([100, 500], **kw), rtol=1e-8)
    a, b = it.N2([100, 500], **kw), it.N2([100, 500], lenses="full", **kw)
    assert np.allclose(a, it.rec.N2([100, 500], clpp=it.clpp_res, **kw), rtol=1e-12)
    assert np.all(np.abs(a) < 0.5 * np.abs(b)) and "gradgrad" in it.rec.spec
    with pytest.raises(ValueError, match="norm"):
        it.N2([100], norm="Kappa")
    # N2_M: step 0 matches QE, default uses residual lenses and attaches gradgrad automatically
    n2m_0 = it.N2_M([100, 500], step=0, nq=(12, 8))
    assert np.allclose(n2m_0, rec.N2_M([100, 500], nq=(12, 8)), rtol=1e-8)
    n2m_it = it.N2_M([100, 500], nq=(12, 8))
    assert np.allclose(n2m_it, it.rec.N2_M([100, 500], clpp=it.clpp_res, nq=(12, 8)), rtol=1e-12)
    n2m_full = it.N2_M([100, 500], lenses="full", nq=(12, 8))
    assert np.all(np.abs(n2m_it) < np.abs(n2m_full))


@pytest.mark.medium
def test_noise_correction(monkeypatch):
    """The change of the residual B modes from the one-crossing term against its sum over lens wavevectors on a lattice."""
    lmax, dl = 600, 20.0
    it = hiphi.IterativeLensing(hiphi.Experiment(1.0, 1.0, lmin=30, lmax_T=lmax, lmax_P=lmax), "EB", Lmax=lmax, n_iter=6)
    b, rec = it._crossed_BB(), it.steps[-1]
    F, CE = rec.est.filter(), np.real(rec.Cresp)[:, 1, 1]
    CE, FB = CE ** 2 * F[:, 1, 1], F[:, 2, 2]
    k = dl * (np.arange(-60, 61) + 0.0)
    Lv = np.array(np.meshgrid(k, k)).reshape(2, -1)                                        # all |L| < 2 lmax
    at = lambda c, v: np.interp(np.hypot(*v), np.arange(len(c)), c, right=0)
    cross, dot = lambda p, q: p[0] * q[1] - p[1] * q[0], lambda p, q: p[0] * q[0] + p[1] * q[1]
    # the B modes at l from E modes at p and lenses at l - p: p.(l - p) sin 2(angle of p - angle of l)
    g = lambda l, p: dot(p, l - p) * 2 * cross(l, p) * dot(l, p) / np.maximum(dot(l, l) * dot(p, p), 1e-9)
    for l0 in (90, 330, 450):
        l = np.array([l0, 0.0]).reshape(2, 1)
        q = at(it.clpp_res, Lv) * (np.hypot(*Lv) >= 2) * at(CE, l - Lv) * g(l, l - Lv)
        i = np.flatnonzero(q)
        a, c = Lv[:, i][:, :, None], Lv[:, i][:, None]                                     # L and L'; the other B modes at L + L' - l
        l2 = a + c - l[:, :, None]
        d = -np.einsum("i,j,ij", q[i], q[i], at(FB, l2) * g(l2, c - l[:, :, None]) * g(l2, a - l[:, :, None])) * (dl / (2 * np.pi)) ** 4
        assert np.isclose(b[l0], d / it.spec["len_BB"][l0], rtol=0, atol=0.04 * np.abs(b).max()), (l0, b[l0], d / it.spec["len_BB"][l0])
    monkeypatch.setattr(it, "_crossed_BB", lambda: b)                                      # (takes most of the time)
    dN, dBB = it.noise_correction()
    # the noise with N1 is higher, but less than for independent residual lenses, and the B modes are lower in total
    L = np.arange(50, lmax + 1)
    N0, N1 = np.real(it.N0())[L], np.real(it.N1(flat=True))[L]
    assert np.all((dN[L] < 0) & (dN[L] > -0.5 * N1)) and np.isclose(np.mean(dN[L] / N0), -0.0175, rtol=0.05, atol=0), np.mean(dN[L] / N0)
    assert np.all((dBB[30:] < 0) & (dBB[30:] > (b * it.spec["len_BB"][:lmax + 1])[30:])) and len(dBB) == lmax + 1
    assert np.array_equal(it.rho2(N1=np.real(it.N1(flat=True)) + dN) > it.rho2(), np.arange(lmax + 1) > 1)
    e = hiphi.Experiment(6.0, 1.4, lmax_T=200, lmax_P=200)
    for fields, kw, match in (("T", {}, "EB"), ("EB", dict(n_iter=0), "n_iter"), ("EB", dict(solver_lmax_unl=300), "solver_lmax_unl"),
                              ("EB", dict(weights="len"), "weights")):
        with pytest.raises(ValueError, match=match):
            hiphi.IterativeLensing(e, fields, **{"n_iter": 1, "camb": it.camb, **kw}).noise_correction()
    # with Lmax_delens beyond the largest L of the pairs, and with perp_weights
    a, c = (hiphi.IterativeLensing(e, "EB", Lmax=200, Lmax_delens=Ld, n_iter=2, camb=it.camb)._crossed_BB() for Ld in (400, 800))
    assert np.allclose(a, c, rtol=1e-6, atol=1e-12) and a[0] == 0 and a[1] == 0
    bp = hiphi.IterativeLensing(e, "EB", Lmax=200, n_iter=1, camb=it.camb, perp_weights=True)._crossed_BB()
    assert np.all(np.isfinite(bp)) and bp[0] == 0 and bp[1] == 0
    low = hiphi.Experiment(1.0, 1.4, lmin=2, lmax_T=100, lmax_P=10)                                   # (few multipoles)
    assert np.all(np.isfinite(hiphi.IterativeLensing(low, "EB", Lmax=20, n_iter=1, camb=it.camb)._crossed_BB()))


@pytest.mark.medium
def test_noise_derivatives():
    """Against the residual lenses S = (1 - W)^2 C + W^2 N0[S] of a fixed delenser, for lenses of other power C, and the sum over bands."""
    c = spectra.CambLensing(3000)
    exp = hiphi.Experiment(delta_T=1.0, fwhm=1.0, lmin=30, lmax_T=600, lmax_P=600)
    it = hiphi.IterativeLensing(exp, "EB", n_iter=8, camb=c, Lmax=600, Lmax_delens=600, unresolved_E=False)
    dN0, none = it.noise_derivatives([0, 601], n1=False)
    assert none is None and dN0.shape == (601, 1)
    C, W, L = it.clpp[:601], it.W, np.arange(30, 601)

    def noise(a):
        S = it.clpp_res[:601]
        for _ in range(8):
            N = np.nan_to_num(hiphi.Reconstruction(exp, "EB", spec=c.spectra(S, gradgrad=False), Lmax=600).N0(norm="phi").real)
            S = (1 - W) ** 2 * C * (1 + a) + W ** 2 * N
        return N[L]
    expected = np.log(noise(0.05) / noise(-0.05)) / 0.1
    assert np.allclose(dN0[L, 0] / it.N0()[L].real, expected, rtol=0.02) and np.all(expected > 0.1)
    parts = it.noise_derivatives([0, 150, 601], n1=False)[0]
    assert np.allclose(parts.sum(1)[L], dN0[L, 0], rtol=0.01)
    for bad in ([1], [5, 5], [-1, 3], [2.5, 10], [2, 10 ** 5]):
        with pytest.raises(ValueError, match="edges"):
            it.noise_derivatives(bad)


@pytest.mark.medium
def test_unresolved_E():
    """The B modes lensed from unmeasured E: against CAMB's lensed BB, and their effect on N0."""
    from hiphi.reconstruction import _UnresolvedB
    cam = spectra.CambLensing(3500)
    s = cam.spectra(gradgrad=False)
    blind = hiphi.Experiment(delta_T=1e6, fwhm=1.0, lmin=30, lmax_T=800, lmax_P=800)
    b = _UnresolvedB(blind, "EB", s).add(np.zeros(801), s["pp"])        # no E measured: all the lensed B modes
    assert np.max(np.abs(b[2:] / s["len_BB"][2:801] - 1)) < 0.01
    deep = hiphi.Experiment(delta_T=1.0, fwhm=1.0, lmin=30, lmax_T=800, lmax_P=800)
    kw = dict(n_iter=3, camb=cam, Lmax=800)
    new, old = (hiphi.IterativeLensing(deep, "EB", unresolved_E=x, **kw) for x in (True, False))
    np.testing.assert_allclose(new.N0(step=0)[2:], old.N0(step=0)[2:], rtol=1e-12)      # the quadratic estimator
    r = new.N0()[[30, 100, 300, 600]] / old.N0()[[30, 100, 300, 600]]
    assert np.all((r > 1.05) & (r < 1.2)), r            # 1.07-1.14
    t = [hiphi.IterativeLensing(deep, "T", unresolved_E=x, **kw | dict(n_iter=1)).N0()[2:] for x in (True, False)]
    np.testing.assert_array_equal(*t)                                    # no B modes used
    e = hiphi.Experiment(delta_T=6.0, fwhm=1.4, lmin=30, lmax_T=800, lmax_P=800)
    it = hiphi.IterativeLensing(e, "T", n_iter=1, camb=cam, Lmax=800, weights="shear", weights_kw=dict(basis="full"))
    assert len(it.rec.est.terms) == 51
    # extra response R from E modes above lmax_P also acts where n0 == 0 (L > 2 lmax_P)
    it_hi = hiphi.IterativeLensing(deep, "EB", n_iter=2, camb=cam, Lmax=1800, Lmax_delens=1800, solver_lmax_unl=1200)
    assert np.all(it_hi.N0()[1601:] == 0) and np.all(it_hi.W[1601:1800] > 0)
