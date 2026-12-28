"""Other tracers of the lenses in the iterative estimators: the conditional Gaussian prior, the objective of the solver, and the model."""
import numpy as np
import pytest

import hiphi
from hiphi.flatsky.maps import _interp
from hiphi.iterative import CurvedPixelNoise, MAPLensing

LM = 800


@pytest.fixture(scope="module")
def pair(cmb):
    """Two correlated tracers with cross-spectra to kappa."""
    L = np.arange(LM + 1.0)
    kk = np.asarray(cmb["pp"])[:LM + 1] * (L * (L + 1)) ** 2 / 4
    ck = np.array([0.7 * kk, 30 * kk * np.exp(-L / 900)])                        # (in different units)
    ct = np.array([[1.2 * kk + 2e-9, 20 * kk], [20 * kk, 1100 * kk + 3e-5]])
    ct[:, :, 0] = np.inf
    return hiphi.LensingTracers(ck, ct)


def test_conditional_gaussian(cmb, pair):
    """Weights and power against the inverse of the joint covariance of (phi, t_1, t_2)."""
    pp = np.asarray(cmb["pp"])[:LM + 1]
    r2 = pair.rho2(pp)
    for L in (2, 50, 400, LM):
        C = np.zeros((3, 3))
        C[0, 0], C[0, 1:], C[1:, 0], C[1:, 1:] = pp[L], pair.clpt[:, L], pair.clpt[:, L], pair.cltt[:, :, L]
        s = np.sqrt(np.diag(C))
        P = np.linalg.inv(C / s[:, None] / s) / s[:, None] / s
        np.testing.assert_allclose(1 / P[0, 0], pp[L] * (1 - r2[L]), rtol=1e-9)
        np.testing.assert_allclose(-P[0, 1:] / P[0, 0], pair.weights[:, L], rtol=1e-9)
    one = hiphi.LensingTracers.from_correlation(pp, np.full(301, 0.6))
    np.testing.assert_allclose(one.rho2(pp)[2:301], 0.36, rtol=1e-12)
    np.testing.assert_allclose(hiphi.LensingTracers.from_correlation(pp, 0.6).rho2(pp)[2:], 0.36, rtol=1e-12)
    np.testing.assert_allclose(hiphi.LensingTracers.from_correlation(pp, 0.6, norm="phi").cltt[0, 0, 2:], pp[2:], rtol=1e-12)
    N0 = np.where(np.arange(LM + 1) > 600, 0.0, 3e-8)                             # as Reconstruction.N0 without response
    assert np.all(hiphi.LensingTracers.from_noise(pp, N0).rho2(pp)[601:] == 0)
    assert np.all(one.rho2(pp)[301:] == 0) and np.all(np.isinf(one.noise(pp)[301:]))
    N = np.full(LM + 1, 3e-8)
    for norm in ("kappa", "deflection"):
        np.testing.assert_allclose(hiphi.LensingTracers.from_noise(pp, N, norm=norm).noise(pp, norm=norm)[2:], N[2:], rtol=1e-9)
        np.testing.assert_allclose(hiphi.LensingTracers.from_noise(pp, 3e-8, norm=norm).noise(pp, norm=norm)[2:], 3e-8, rtol=1e-9)
    # combining independent tracer sets adds their inverse lensing noises and preserves units and masks
    comb = hiphi.LensingTracers.combine(pair, one, clpp=pp)
    assert comb.n == pair.n + one.n and comb.lmax == LM
    np.testing.assert_allclose(1 / comb.noise(pp)[2:], 1 / pair.noise(pp)[2:] + 1 / one.noise(pp)[2:], rtol=1e-10)
    np.testing.assert_allclose(comb.weights[:2, 301:], pair.weights[:, 301:], rtol=1e-12)
    np.testing.assert_allclose(comb.weights[2, 301:], 0.0)
    np.testing.assert_allclose(comb.cltt[:2, :2, 1:], pair.cltt[:, :, 1:], rtol=1e-12)
    np.testing.assert_allclose(comb.cltt[2, 2, 1:301], one.cltt[0, 0, 1:301], rtol=1e-12)
    # a tracer that is independent noise adds nothing, and one left out by an infinite auto-spectrum does not change the other
    kk = one.clpt[0]
    two = hiphi.LensingTracers([kk, 0 * kk], [[one.cltt[0, 0], 0 * kk], [0 * kk, 1 + 0 * kk]], norm="phi")
    np.testing.assert_allclose(two.rho2(pp), one.rho2(pp), rtol=1e-12)
    cut = hiphi.LensingTracers([kk, kk], [[one.cltt[0, 0], 0 * kk], [0 * kk, np.inf + 0 * kk]], norm="phi")
    np.testing.assert_allclose(cut.rho2(pp), one.rho2(pp), rtol=1e-12)


def test_input_checks(cmb, pair):
    pp = np.asarray(cmb["pp"])[:LM + 1]
    with pytest.raises(ValueError, match="correlation"):
        hiphi.LensingTracers(pp, 0.9 * pp, norm="phi").rho2(pp)
    with pytest.raises(ValueError, match="positive definite"):
        hiphi.LensingTracers([pp, pp], [[pp, 1.1 * pp], [1.1 * pp, pp]])
    with pytest.raises(ValueError, match="shape"):
        hiphi.LensingTracers([pp, pp], pp)
    exp = hiphi.Experiment(delta_T=5.0, fwhm=1.0, lmin=30, lmax_T=300, lmax_P=300)
    kw = dict(spec=cmb, sky="flat", n=48, box=np.radians(15.0), lmax_unl=400)
    mp, plain = MAPLensing(exp, "EB", tracers=pair, **kw), MAPLensing(exp, "EB", **kw)
    data, phi = mp.simulate(rng=1)
    maps = mp.simulate_tracers(phi, rng=2)
    with pytest.raises(ValueError, match="tracer_maps"):
        mp.run(*data)
    with pytest.raises(ValueError, match="tracers="):
        plain.run(*data, tracer_maps=maps)
    with pytest.raises(ValueError, match="nan"):
        hiphi.LensingTracers(pp * np.nan, pp, norm="phi")
    with pytest.raises(ValueError, match="finite"):
        hiphi.LensingTracers(np.where(np.arange(LM + 1) == 10, np.inf, pp), 2 * pp, norm="phi")
    with pytest.raises(ValueError, match="shape"):
        hiphi.LensingTracers([], [])
    with pytest.raises(ValueError, match="non-negative"):
        hiphi.LensingTracers(pp, -pp, norm="phi")
    with pytest.raises(ValueError, match="zero"):
        hiphi.LensingTracers(pp, np.where(np.arange(LM + 1) == 10, 0.0, 2 * pp), norm="phi")
    with pytest.raises(ValueError, match="non-negative"):
        hiphi.LensingTracers.from_noise(pp, -1.0)
    with pytest.raises(ValueError, match=r"\|rho\| < 1"):
        hiphi.LensingTracers.from_correlation(pp, 1.0)
    with pytest.raises(ValueError, match="finite"):
        hiphi.LensingTracers.from_correlation(pp, np.inf)
    with pytest.raises(ValueError, match="clpp"):
        pair.rho2(pp, Lmax=LM + 1)
    with pytest.raises(ValueError, match="non-negative"):
        pair.rho2(-pp)
    with pytest.raises(ValueError, match="at least one"):
        hiphi.LensingTracers.combine(clpp=pp)
    with pytest.raises(ValueError, match="nan"):
        mp.prior_mean([maps[0] * np.nan, maps[1]])
    with pytest.raises(ValueError, match="2 tracers"):
        mp.run(*data, tracer_maps=maps[0])
    res = mp.run(*data, tracer_maps=maps)
    with pytest.raises(ValueError, match="CMB alone"):
        res.debiased_spectrum()
    with pytest.raises(ValueError, match="CMB alone"):
        plain.debiased_spectrum(res, W=np.ones(301))
    # full-sky prior_mean accepts tracer maps matching tracers.lmax < mp.Lmax and rejects maps too short for active weights
    from hiphi.iterative.solver import _cut
    short_tr = hiphi.LensingTracers.from_correlation(pp[:61], 0.6)
    mp_full = MAPLensing(hiphi.Experiment(delta_T=20.0, fwhm=10.0, lmin=2, lmax_T=80, lmax_P=80),
                         "T", spec=cmb, Lmax=100, lmax_unl=100, tracers=short_tr)
    phi_f = mp_full.simulate(rng=1)[1]
    t_full = mp_full.simulate_tracers(phi_f, rng=2)[0]
    t_60 = _cut(t_full, 60)
    np.testing.assert_allclose(mp_full.prior_mean(t_60), mp_full.prior_mean(t_full))
    with pytest.raises(ValueError, match="ends at"):
        mp_full.prior_mean(_cut(t_full, 50))


@pytest.mark.parametrize("sky", ["full", "flat"])
def test_simulated_tracers(cmb, pair, sky):
    """simulate_tracers has the spectra of the tracers on both full and flat skies, and prior_mean the correlation rho with the lenses."""
    if sky == "full":
        exp = hiphi.Experiment(delta_T=20.0, fwhm=10.0, lmin=2, lmax_T=250, lmax_P=250)
        mp = MAPLensing(exp, "T", spec=cmb, Lmax=250, lmax_unl=300, tracers=pair)
        edges = np.array([30, 250])
        L = np.arange(30, 250)
        mean = lambda c: np.sum((2 * L + 1) * c[L]) / np.sum(2 * L + 1)          # noqa: E731
    else:
        exp = hiphi.Experiment(delta_T=20.0, fwhm=2.0, lmin=30, lmax_T=300, lmax_P=300)
        mp = MAPLensing(exp, "T", spec=cmb, Lmax=300, lmax_unl=350, sky="flat", n=128, box=np.radians(20.0), tracers=pair)
        edges = np.array([50, 300])
        L = np.arange(50, 300)
        mean = lambda c: np.sum((2 * L + 1) * c[L]) / np.sum(2 * L + 1)          # noqa: E731
    w = 1 / np.sqrt(np.einsum("iil->il", pair.cltt))                              # whitened
    pw = [np.where(mp.keep, x[mp._lidx] if sky == "full" else _interp(x, mp.op.t), 0.0) for x in w]
    n_mc = 1 if sky == "full" else 16                                             # (same mode count as full sky)
    vals, rhos = [], []
    for s in range(n_mc):
        phi = mp.simulate(rng=1 + s)[1]
        a, b = mp.simulate_tracers(phi, rng=1 + s)                                # (the same seed: independent noise)
        vals.append([mp.band_power(x, y, edges)[1][0] for x, y in ((a * pw[0], a * pw[0]), (b * pw[1], b * pw[1]),
                                                                    (a * pw[0], b * pw[1]))])
        rhos.append(mp.correlation(mp.prior_mean([a, b]), phi, np.array([100, 150, 200, 250]))[1])
    for got, c in zip(np.mean(vals, 0), (np.ones(LM + 1), np.ones(LM + 1), pair.cltt[0, 1] * w[0] * w[1])):
        assert abs(got - mean(c)) < 0.03                                          # (0.4% for 60000 modes)
    want = np.sqrt(pair.rho2(np.asarray(cmb["pp"])[:251]))[[125, 175, 225]]
    np.testing.assert_allclose(np.mean(rhos, 0), want, atol=0.02 if sky == "full" else 0.03)


@pytest.mark.medium
@pytest.mark.parametrize("sky,mask", [("flat", False), ("full", False), ("full", True)])
def test_objective_gradient(cmb, pair, sky, mask):
    """The gradient with a prior mean is that of the objective, and the mean enters as it should."""
    from test_iterative_solver import _fd_check
    if sky == "flat":
        geo = dict(sky="flat", n=48, box=np.radians(15.0))
    else:
        geo = {}
    kw = dict(spec=cmb, tracers=pair, lmax_unl=100 if sky == "full" else 400, epsilon=1e-11, **geo)
    ld = 64 if sky == "full" else 300
    if mask:
        import ducc0
        th = ducc0.healpix.Healpix_Base(32, "RING").pix2ang(np.arange(12 * 32 ** 2))[:, 0]
        ninv = np.where(np.abs(np.cos(th)) > 0.3, (4 * np.pi / len(th)) / (5 * hiphi.spectra.ARCMIN) ** 2, 0.0)
        mp = MAPLensing(noise=CurvedPixelNoise.healpix(32, ld, ninv_T=ninv, fields="T"), mf="none", **kw)
    else:
        mp = MAPLensing(hiphi.Experiment(delta_T=5.0, fwhm=1.0, lmin=2 if sky == "full" else 30, lmax_T=ld, lmax_P=ld), "TEB", **kw)
    data, phi = mp.simulate(rng=1)
    mu = mp.prior_mean(mp.simulate_tracers(phi, rng=2))
    d = mp.data(*data) if not mask else mp.data(t=data[0])
    ev = mp.evaluate
    mp.evaluate = lambda *a, **k: ev(*a, mu=mu, **k)                              # (as run does)
    fd, an = _fd_check(mp, phi, d, np.random.default_rng(3))
    assert abs(fd - an) < 1e-4 * abs(an)
    x = np.where(mp.keep, phi, 0)
    J0, G0, _ = ev(x, d, cg_tol=1e-10)
    J1, G1, _ = ev(x, d, cg_tol=1e-10, mu=mu)
    np.testing.assert_allclose(J1 - J0, 0.5 * mp.dot(mu, mp.prior * mu) - mp.dot(x, mp.prior * mu), rtol=1e-6)
    np.testing.assert_allclose(G1 - G0, -mp.prior * mu, atol=1e-9 * np.max(np.abs(mp.prior * mu)))


@pytest.mark.medium
def test_run_with_tracer(cmb):
    """EB with a tracer: the correlation with the lenses is higher than that of either, by about what the model says, and the default
    normalization gives a unit response."""
    exp = hiphi.Experiment(delta_T=3.0, fwhm=1.0, lmin=30, lmax_T=1500, lmax_P=1500)
    pp = np.asarray(cmb["pp"])
    tr = hiphi.LensingTracers.from_correlation(pp, 0.75 * np.exp(-np.arange(2001) / 4000))
    kw = dict(spec=cmb, sky="flat", n=160, box=np.radians(12.0))
    mp, plain = MAPLensing(exp, "EB", tracers=tr, **kw), MAPLensing(exp, "EB", **kw)
    it, it0 = mp.forecast(n_iter=4), plain.forecast(n_iter=4)
    edges = np.array([100, 300, 500, 800, 1200])
    n1, n10 = it.N1(flat=True), it0.N1(flat=True)
    got, got0, resp = [], [], []
    for s in range(2):
        data, phi = mp.simulate(rng=s)
        maps = mp.simulate_tracers(phi, rng=100 + s)
        res, r0 = mp.run(*data, tracer_maps=maps), plain.run(*data)
        assert res.converged
        got.append(mp.correlation(res.phi[-1], phi, edges)[1] ** 2)
        got0.append(plain.correlation(r0.phi[-1], phi, edges)[1] ** 2)
        x = res.normalized(norm="phi")
        resp.append(mp.band_power(x, phi, edges)[1] / mp.band_power(phi, None, edges)[1])
        # the same answer from another starting point
        far = mp.run(*data, tracer_maps=maps, init="zero")
        assert mp.dot(far.phi[-1] - res.phi[-1], mp.prior * (far.phi[-1] - res.phi[-1])) < 1e-3 * mp.dot(phi, mp.prior * phi)
    got, got0 = np.mean(got, 0), np.mean(got0, 0)
    L = np.array([200, 400, 650, 1000])
    model, model0 = it.rho2(N1=n1)[L], it0.rho2(N1=n10)[L]
    assert np.all(got > got0 + 0.3 * (model - model0)) and np.all(got > tr.rho2(pp)[L])
    np.testing.assert_allclose(got, model, atol=0.05)
    np.testing.assert_allclose(np.mean(resp, 0), 1, atol=0.08)


def test_information_limits(cmb):
    """Without information in the CMB the estimate is mu; a tracer of high correlation is not declared converged too early."""
    pp = np.asarray(cmb["pp"])
    kw = dict(spec=cmb, sky="flat", n=48, box=np.radians(15.0), lmax_unl=400)
    ex = lambda d: hiphi.Experiment(delta_T=d, fwhm=1.0, lmin=30, lmax_T=300, lmax_P=300)      # noqa: E731
    power = lambda mp, a: mp.dot(a, mp.prior * a)                                             # noqa: E731
    for delta, rho, tol in ((1e4, 0.7, 1e-3), (3.0, 0.98, 1e-2)):
        mp = MAPLensing(ex(delta), "EB", tracers=hiphi.LensingTracers.from_correlation(pp, rho), **kw)
        data, phi = mp.simulate(rng=1)
        maps = mp.simulate_tracers(phi, rng=1)
        x, mu = mp.run(*data, tracer_maps=maps).phi[-1], mp.prior_mean(maps)
        if delta > 100:
            assert power(mp, x - mu) < tol ** 2 * power(mp, mu)
        else:
            best = mp.run(*data, tracer_maps=maps, grad_tol=1e-6).phi[-1]
            assert power(mp, x - best) < tol ** 2 * power(mp, best - mu)


@pytest.mark.medium
def test_forecast(cmb):
    """No tracer information leaves the model unchanged; tracers lower the residual lensing, N0 and N1; rho2 combines the two."""
    exp = hiphi.Experiment(delta_T=2.0, fwhm=1.0, lmin=30, lmax_T=1000, lmax_P=1000)
    cam = hiphi.CambLensing(3000)
    pp = np.asarray(cam.spectra(gradgrad=False)["pp"])
    kw = dict(n_iter=2, camb=cam, Lmax=1000)
    a = hiphi.IterativeLensing(exp, "EB", **kw)
    z = hiphi.IterativeLensing(exp, "EB", tracers=hiphi.LensingTracers.from_correlation(pp, np.zeros(1001)), **kw)
    b = hiphi.IterativeLensing(exp, "EB", tracers=hiphi.LensingTracers.from_correlation(pp, np.full(2001, 0.8)), **kw)
    np.testing.assert_allclose(z.N0(), a.N0(), rtol=1e-10)
    L = np.arange(10, 1001)
    assert np.all(b.N0()[L] < a.N0()[L]) and np.all(b.W[2:2001] >= 0.64 - 1e-12) and np.all(b.W[2:1001] > a.W[2:1001])
    np.testing.assert_allclose(b.N0(step=0), a.N0(step=0), rtol=1e-12)
    C, n = pp[L] * (L * (L + 1.0)) ** 2 / 4, b.N0()[L]
    next_ = C * (1 / 0.64 - 1)
    np.testing.assert_allclose(b.rho2(N1=False)[L], C / (C + 1 / (1 / n + 1 / next_)), rtol=1e-9)
    np.testing.assert_allclose(a.rho2(N1=np.zeros(1001))[L], C / (C + a.N0()[L]), rtol=1e-9)
    with pytest.raises(ValueError, match="N1"):
        a.rho2(N1=np.zeros(10))


def test_tracers_curl_and_continue(cmb, pair):
    """Tracers work with curl=True (prior mean on the gradient only) and with init=res continuation."""
    exp = hiphi.Experiment(delta_T=5.0, fwhm=1.0, lmin=30, lmax_T=300, lmax_P=300)
    mp = MAPLensing(exp, "EB", spec=cmb, sky="flat", n=48, box=np.radians(15.0), lmax_unl=400, curl=True, tracers=pair)
    data, phi = mp.simulate(rng=4)
    maps = mp.simulate_tracers(phi, rng=5)
    r1 = mp.run(*data, tracer_maps=maps, n_iter=2)
    r2 = mp.run(*data, tracer_maps=maps, init=r1, n_iter=15)
    assert r2.converged and r2.Omega is not None and len(r2.phi) >= 2
