"""Quadratic reconstruction from pixel maps with uneven depth and a mask: the kappa-filter, and the debiasing of the spectra."""
import warnings
from types import SimpleNamespace

import ducc0
import numpy as np
import pytest

import hiphi
from hiphi import maps
from hiphi.flatsky.maps import annular_average, lgrid, normalize_flat, qe_flat
from hiphi.iterative import CurvedPixelNoise, FlatPixelNoise, MAPLensing, PatchPixelNoise, QuadraticLensing, gaussian_beam
from hiphi.iterative.quadratic import _Rings
from hiphi.spectra import ARCMIN


def flat(cmb, h, box, lmax, Lmax, dT, fields="EB", beam=3.0, **kw):
    """Solver for the inverse noise variance h relative to dT muK-arcmin on a flat box"""
    n = len(h)
    px, b = (box / n) ** 2, gaussian_beam(beam, lmax, lmin=10)
    noise = FlatPixelNoise(n, box, lmax, ninv_T=h * px / (dT * ARCMIN) ** 2, ninv_P=0.5 * h * px / (dT * ARCMIN) ** 2, beam_T=b, beam_P=b,
                           fields=fields, nthreads=kw.pop("nthreads", 1))
    return MAPLensing(spec=cmb, Lmax=Lmax, noise=noise, nthreads=1, **kw)


def disc(n, amp=1.2):
    """Depth of a disc with an apodized edge, varying by exp(2 amp) along one axis"""
    x = np.arange(n) / n - 0.5
    r = np.hypot(*np.meshgrid(x, x, indexing="ij"))
    return np.exp(amp * np.sin(2 * np.pi * x))[:, None] * np.where(r < 0.42, np.cos(np.pi / 2 * np.clip((r - 0.35) / 0.07, 0, 1)) ** 2, 0)


@pytest.mark.parametrize("fields", ["T", "EB", "TEB"])
def test_uniform_flat(cmb, fields):
    """For a uniform depth without a mask: the estimator of Reconstruction, times the isotropic kappa-filter."""
    n, box, lmax, Lmax = 64, np.radians(20.0), 400, 200
    mp = flat(cmb, np.ones((n, n)), box, lmax, Lmax, 5.0, fields, lmax_unl=500)
    d, _ = mp.simulate(rng=1)
    b = hiphi.flatsky.maps._interp(gaussian_beam(3.0, lmax, lmin=10), mp.op.t)
    inv = np.divide(1, b, out=np.zeros_like(b), where=b > 0)
    T, E, B = hiphi.flatsky.maps.teb_from_maps(*d, box)
    e = hiphi.Experiment(5.0, 3.0, lmin=30, lmax_T=lmax, lmax_P=lmax)
    rec = hiphi.Reconstruction(e, fields, spec=cmb, Lmax=Lmax)
    want = normalize_flat(rec, qe_flat(rec, *(None if a is None else a * inv for a in (T, E, B)), box, Lmax=Lmax), box)
    for f in ("cmb", "kappa"):
        q = QuadraticLensing(mp, f, lmin=30, cg_tol=1e-9)
        assert len(q.patches) == 1 and np.allclose(q.patches.N0()[2:], rec.N0()[2:], rtol=1e-9, atol=0)
        got = q.estimate(q.filter(*d)) * q._half
        x = want * q._modes(q.patches.w[0])
        s = mp.keep & (mp.op.t > 5)
        assert np.allclose(got[s], x[s], rtol=0, atol=2e-3 * np.abs(x[s]).max()), f


def test_uniform_curved(cmb):
    """The same on the full sky."""
    lmax, Lmax = 60, 60
    w = maps.GLGrid(2 * lmax, lmax).wpix
    noise = CurvedPixelNoise.gl(2 * lmax, lmax, ninv_T=w / (30 * ARCMIN) ** 2, beam_T=gaussian_beam(30.0, lmax), fields="T")
    mp = MAPLensing(spec=cmb, Lmax=Lmax, lmax_unl=lmax + 20, noise=noise)
    (t, _, _), _ = mp.simulate(rng=1)
    rec = hiphi.Reconstruction(hiphi.Experiment(30.0, 30.0, lmin=5, lmax_T=lmax), "T", spec=cmb, Lmax=Lmax)
    alm = noise.data_to_harm(noise.prepare_data(t=t))[0]
    l = maps.packed_index(lmax)[0]
    alm = np.where(l > 1, alm * (30 * ARCMIN) ** 2 / np.maximum(gaussian_beam(30.0, lmax)[l], 1e-9) ** 2, 0)
    want = maps.packed_from_full(rec.normalize(maps.qe_alm(rec, alm, None, None)))
    for f in ("cmb", "kappa"):
        q = QuadraticLensing(mp, f, lmin=5, cg_tol=1e-9)
        got = q.estimate(q.filter(t)) * q._half
        x = want * q.patches.w[0][mp._lidx]                                               # (L = 1 has no prior power: not in the kappa-filter)
        assert np.allclose(got, x, rtol=0, atol=1e-6 * np.abs(x).max()) and (abs(got[1]) > 0) == (f == "cmb"), f
        cl = q.power(q.estimate(q.filter(t)))
        assert np.allclose(cl[2:], maps.alm_power(want)[2:], rtol=1e-6, atol=0)
        seen = (2 * np.arange(1, 10) + 1) * (q.patches.area[1:10] > 0)
        assert np.isclose(q.power(q.estimate(q.filter(t)), bands=[1, 10])[0], np.average(cl[1:10], weights=seen))
        with pytest.raises(ValueError, match="edges"):
            q.power(q.estimate(q.filter(t)), bands=[2, 80])
        mean = [np.average(cl[a:b], weights=2 * np.arange(a, b) + 1) for a, b in ((2, 10), (10, 61))]
        assert np.allclose(q.power(q.estimate(q.filter(t)), bands=[2, 10, 61]), mean)


def test_kappa_filter_dense(cmb):
    """The kappa-filter against the solution with dense matrices, on the flat sky, the sphere and a patch turned to the pole."""
    rng = np.random.default_rng(2)
    n, box = 20, np.radians(20.0)
    h = disc(n) * np.exp(0.5 * rng.normal(size=(n, n)))
    mp = flat(cmb, h, box, 150, 150, 3.0, "T", beam=20.0, lmax_unl=150)
    q = QuadraticLensing(mp, n_patches=8, cg_tol=1e-10, cg_maxiter=500)
    g = np.where(mp.keep, np.fft.fft2(rng.normal(size=(n, n))), 0)
    x = np.fft.fftfreq(n, 1 / n)
    k = np.stack(np.meshgrid(x, x, indexing="ij"), -1).reshape(-1, 2)[mp.keep.ravel()]
    F = np.exp(2j * np.pi * k @ np.stack(np.meshgrid(np.arange(n), np.arange(n), indexing="ij"), -1).reshape(-1, 2).T / n) / n           # (modes, pixels)
    on = q.patches.index >= 0
    ninv, norm = (np.where(on, x[q.patches.index], 0).ravel() for x in (1 / q.patches.N_eff, 1 / (q.patches.N_eff * q.patches.R_eff)))
    assert np.allclose(norm[on.ravel()], 1, rtol=0, atol=0.05)                             # an estimator with N0 = 1 / R
    C = q._modes(q.patches.clkk)[mp.keep]
    u = 1 / q._half[mp.keep]
    got = q._normalize(g)[mp.keep] / u
    want = np.linalg.solve(np.diag(1 / C) + F.conj() @ (ninv[:, None] * F.T), F.conj() @ (norm * (F.T @ (g[mp.keep] * u))))
    assert np.allclose(got, want, rtol=0, atol=1e-7 * np.abs(want).max())

    nside, lmax = 16, 24
    hb = ducc0.healpix.Healpix_Base(nside, "RING")
    th, ph = hb.pix2ang(np.arange(hb.npix())).T
    h = (np.abs(np.sin(th) * np.cos(ph) - 0.3) < 0.5) * np.exp(np.cos(th))
    noise = CurvedPixelNoise.healpix(nside, lmax, ninv_T=h * hb.pix_area() / (100 * ARCMIN) ** 2, beam_T=gaussian_beam(300.0, lmax), fields="T")
    small = dict(cmb, pp=3e3 * cmb["pp"])
    mp = MAPLensing(spec=small, Lmax=20, lmax_unl=lmax, noise=noise)
    q = QuadraticLensing(mp, n_patches=8, cg_tol=1e-10, cg_maxiter=500)
    l, m = maps.packed_index(20)
    g = np.where(mp.keep, rng.normal(size=len(l)) + 1j * rng.normal(size=len(l)) * (m > 0), 0)
    # real coordinates: a = (Re a_l0, sqrt 2 Re a_lm, sqrt 2 Im a_lm), an orthonormal basis for the inner product
    keep = np.flatnonzero(mp.keep)
    basis = [(i, c) for i in keep for c in ((1.0,) if m[i] == 0 else (np.sqrt(0.5), 1j * np.sqrt(0.5)))]

    def alm(i, c):
        a = np.zeros(len(l), complex)
        a[i] = c
        return a
    Y = np.array([ducc0.sht.synthesis(alm=alm(i, c)[None], spin=0, lmax=20, nthreads=1, **hb.sht_info())[0] for i, c in basis])
    part = lambda a, i, c: a[i].real if m[i] == 0 else np.sqrt(2) * (a[i].real if complex(c).imag == 0 else a[i].imag)
    coef = lambda a: np.array([part(a, i, c) for i, c in basis])
    on = q.patches.index >= 0
    S, seen = (np.where(on, x[q.patches.index], 0) * hb.pix_area() for x in (1 / q.patches.N_eff, 1 / (q.patches.N_eff * q.patches.R_eff)))
    ls = l[[i for i, _ in basis]]
    rhs = Y @ (seen * (Y.T @ coef(g / np.where(mp.keep, q._half, 1))))
    want = np.linalg.solve(np.diag(1 / q.patches.clkk[ls]) + (Y * S) @ Y.T, rhs)
    got = coef(q._normalize(g) * q._half)
    assert np.allclose(got, want, rtol=0, atol=1e-7 * np.abs(want).max())


@pytest.mark.medium
def test_patch_at_pole(cmb):
    """The points of a small patch turned to the pole give the estimate of the same maps on the full sky."""
    nside, lmax, Lmax = 128, 200, 150
    hb = ducc0.healpix.Healpix_Base(nside, "RING")
    th, ph = hb.pix2ang(np.arange(hb.npix())).T
    r = np.arccos(np.clip(np.sin(th) * np.sin(1.1) * np.cos(ph - 2.0) + np.cos(th) * np.cos(1.1), -1, 1))
    h = np.where(r < np.radians(8), np.cos(np.pi / 2 * np.clip((np.degrees(r) - 6) / 2, 0, 1)) ** 2 * np.exp(5 * (th - 1.1)), 0)
    b = gaussian_beam(20.0, lmax)
    noise = CurvedPixelNoise.healpix(nside, lmax, ninv_T=h * hb.pix_area() / (20 * ARCMIN) ** 2, beam_T=b, fields="T")
    kw = dict(spec=cmb, Lmax=Lmax, lmax_unl=lmax + 50)
    mp, cap = MAPLensing(noise=noise, **kw), MAPLensing(noise=noise.at_pole(), cap=True, **kw)
    (t, _, _), _ = mp.simulate(rng=3)
    a, c = (QuadraticLensing(x, n_patches=8, cg_tol=1e-7) for x in (mp, cap))
    assert np.allclose(a.patches.area, c.patches.area, rtol=1e-6, atol=0)
    x, y = a.estimate(a.filter(t)), cap.noise.to_sky(c.estimate(c.filter(t)))
    assert np.allclose(x, y, rtol=0, atol=3e-3 * np.abs(x).max())


@pytest.fixture(scope="module")
def survey(cmb):
    """Simulations of a disc whose depth varies by a factor of 55, with all the lensed power: solver, filtered maps (nsim, ...) and lenses"""
    n, box = 160, np.radians(14.0)
    mp = flat(cmb, disc(n, 2.0), box, 1000, 1000, 5.0, "EB", beam=2.0, lmax_unl=1100)
    q = QuadraticLensing(mp, lmin=30, n1_nodes=2, cg_tol=1e-4)
    s = [mp.simulate(rng=[11, i], lmax_sim=2000, Lmax_sim=2000) for i in range(60)]
    return mp, q, np.array([q.filter(*d) for d, _ in s]), np.array([np.where(mp.keep, p, 0) for _, p in s])


@pytest.mark.medium
def test_debiased(cmb, survey):
    """Response, realization-dependent N0 and debiased spectrum of masked maps with uneven depth, against the lenses and the patches.
    The patches miss the edges of this small mask: a few % of the response and up to 10% of N0, which the simulations measure."""
    mp, q, x, phi = survey
    d = q.patches.likelihood_data([60, 150, 300, 500, 800], dl=20, step=100)
    n, C = len(x), d.bin(d.clkk)
    e = [q.estimate(a) for a in x]
    P = np.array([q._binned(p, p, d, np.ones(mp.Lmax + 1)) for p in phi])
    r = np.array([q.cross_power(a, p, d) for a, p in zip(e, phi)])
    R = r.mean(0) / P.mean(0)
    assert np.all((R > 0.88) & (R < 1.02)), R
    cov = q.simulated_cov(x, d, n_rd=8)
    # the response with the weights of the estimate: its square is that of the power, to the variance of the response over the area
    A, err = q.mc_response(x, phi, d)
    lens = np.array([q._binned(t, t, d, q._area_lenses) for t in map(q._weighted, phi)])
    assert np.all((lens.mean(0) / P.mean(0) > 0.9) & (lens.mean(0) / P.mean(0) < 1.1))
    dev = cov.samples - A ** 2 * lens
    assert np.all(np.abs(dev.mean(0)) < 3.5 * dev.std(0, ddof=1) / np.sqrt(n) + 0.05 * C) and np.all(err < 0.03), (A, err, dev.mean(0) / C)
    dev = cov.samples - R ** 2 * P
    assert np.all(np.abs(dev.mean(0)) < 3.5 * dev.std(0, ddof=1) / np.sqrt(n) + 0.03 * C), (dev.mean(0) / C, dev.std(0) / np.sqrt(n) / C)
    v = np.diag(cov.cov) / np.diag(d.cov)
    assert np.all((v > 0.5) & (v < 1.8)), v
    # the noise of an RDN0 from few simulations is divided out
    few = q.simulated_cov(x, d, n_rd=2)
    raw = [np.mean(c.samples.var(0) / np.diag(cov.cov)) for c in (few, cov)]
    assert raw[0] > 1.3 * raw[1] and np.isclose(np.mean(np.diag(few.cov) / np.diag(cov.cov)), 1, rtol=0, atol=0.15), raw
    cmb_sims = [{"EE": (1 + 0.01 * i) * cmb["len_EE"]} for i in range(6)]
    c = q.simulated_cov(x[:6], d, n_rd=2, cmb=cmb_sims)
    assert np.allclose(c.samples - c.samples_same_sky, [d.cmb_correction(s) for s in cmb_sims], rtol=1e-9, atol=1e-20)
    with pytest.raises(ValueError, match="another noise"):
        QuadraticLensing(mp, "cmb", lmin=30, n1_nodes=1).simulated_cov(x, d)
    # the N0 of one sky is close to that of the patches, and follows independent noise that the simulations do not have
    rd, err = q.rdn0(x[0], x[1:25], d)
    N0 = d.bin(d.N0)
    assert np.all((rd / N0 > 0.85 - 3 * err / N0) & (rd / N0 < 1.05 + 3 * err / N0)), rd / N0
    # its noise is that which simulated_cov adds for the RDN0 of the data
    e2 = np.mean([q.rdn0(a, x[i:i + 24], d)[1] ** 2 for a, i in zip(x[:6], (6, 30, 6, 30, 6, 30))], 0)
    a, b = (np.diag(q.simulated_cov(x[:6], d, n_rd=2, n_data=k).cov) for k in (None, 24))
    ratio = np.mean(e2 / ((b / a - 1) * np.diag(d.cov)))
    assert np.isclose(ratio, 1, rtol=0, atol=0.3), ratio
    # all the steps
    assert np.allclose(q.bandpowers(x[0], x[1:9], d), q.power(e[0] - np.mean(e[1:9:2], 0), e[0] - np.mean(e[2:9:2], 0), d)
                       - q.rdn0(x[0], x[1:9], d)[0] - d.bin(d.N1), rtol=1e-3, atol=0)
    assert np.allclose(q.bandpowers(x[0], x[1:8], d), q.power(e[0] - np.mean(e[1:8:2], 0), e[0] - np.mean(e[2:8:2], 0), d)
                       - q.rdn0(x[0], x[1:8], d)[0] - d.bin(d.N1), rtol=1e-3, atol=0)                       # (an odd number)
    more = np.array([a + 0.3 * (b - c) for a, b, c in zip(x[:6], x[30:36], x[36:42])])                      # 18% more power
    up = np.mean([q.rdn0(a, x[42:50], d)[0] for a in more], 0) / np.mean([q.rdn0(a, x[42:50], d)[0] for a in x[:6]], 0)
    assert np.allclose(up, 1 + 2 * 0.18, rtol=0.04, atol=0), up
    a, b = q.mean_field(x)
    assert np.allclose(0.5 * (a + b), np.mean(e, 0), rtol=0, atol=2e-3 * np.abs(a).max())


@pytest.mark.medium
def test_kappa_filter_gain(survey):
    """The correlation with the lenses for the two filters, against the patches, at L > 100.  At lower L (wavelengths of more than a third of
    this small area) the edges matter, and the kappa-filter gains nothing, but it must not amplify what leaks through them."""
    mp, q, x, phi = survey
    E = [40, 100, 200, 400]
    c = QuadraticLensing(mp, "cmb", lmin=30, cg_tol=1e-4)
    rho2, want = [], []
    for u in (q, c):
        e = np.array([u.estimate(a) for a in x])
        e = (e - e.mean(0)) * np.sqrt(len(x) / (len(x) - 1))
        auto = np.mean([mp.band_power(a, None, E)[1] for a in e], 0)
        cross = np.mean([mp.band_power(a, p, E)[1] for a, p in zip(e, phi)], 0)
        rho2.append(cross ** 2 / auto / np.mean([mp.band_power(p, None, E)[1] for p in phi], 0))
        p = u.patches
        C = np.where(p.clkk > 0, p.clkk, 1)
        rho2_L = (p.fsky @ p.w) ** 2 / np.sum(p.fsky[:, None] * p.w ** 2 * (1 + p.N0_local / C), 0) / p.fsky.sum()
        want.append(annular_average(rho2_L, mp.op.n, mp.op.box, E, lmax=mp.Lmax))
    gain, pred = rho2[0] / rho2[1], want[0] / want[1]
    assert pred[1] > 1.1 and np.allclose(gain[1:], pred[1:], rtol=0.06, atol=0) and gain[0] > 0.8, (gain, pred)


@pytest.mark.medium
def test_mc_n1(cmb):
    """The Monte Carlo N1 of uneven depth against that of the patches."""
    n, box = 100, np.radians(12.0)
    x = np.arange(n) / n
    mp = flat(cmb, np.exp(1.2 * np.sin(2 * np.pi * x))[:, None] * np.ones((n, n)), box, 1000, 1000, 3.0, "EB", beam=2.0, lmax_unl=1100)
    q = QuadraticLensing(mp, lmin=30, n1_nodes=3, cg_tol=1e-4)
    same, diff = [], []
    for i in range(40):
        p = [mp.simulate(rng=[1, i, k])[1] for k in range(2)]                           # lenses to Lmax
        X = [[q.filter(*mp.simulate(rng=[2, i, a, k], phi=p[a])[0]) for k in range(2)] for a in range(2)]
        same += [(X[0][0], X[0][1]), (X[1][0], X[1][1])]
        diff += [(X[0][0], X[1][1]), (X[1][0], X[0][1])]
    E = [200, 400, 600, 800, 1000]
    n1, err = q.mc_n1(same, diff, E, group=2)
    pp = np.zeros(2001)
    pp[:1001] = cmb["pp"][:1001]                                                        # the lenses of the simulations
    want = annular_average(q.patches.N1(clpp=pp), n, box, E, lmax=1000)
    assert np.all(np.abs(n1 - want) < 4 * err + 0.05 * want), (n1 / want, err / want)
    assert np.all(err < 0.25 * want)


@pytest.mark.parametrize("sky", ["flat", "full"])
def test_weighted_lenses(cmb, sky):
    """The lenses with the weights of the patches: for a uniform depth the lenses themselves, times the weight."""
    if sky == "flat":
        mp = flat(cmb, np.ones((48, 48)), np.radians(15.0), 400, 300, 5.0, "EB", lmax_unl=450)
    else:
        lmax = 60
        ninv = maps.GLGrid(2 * lmax, lmax).wpix / (10 * ARCMIN) ** 2
        noise = CurvedPixelNoise.gl(2 * lmax, lmax, ninv_P=ninv, beam_P=gaussian_beam(30.0, lmax), fields="EB")
        mp = MAPLensing(noise=noise, spec=cmb, Lmax=lmax, lmax_unl=lmax + 20)
    for f in ("kappa", "cmb"):
        q = QuadraticLensing(mp, f, Leff=(20, 40), cg_tol=1e-9)
        phi = np.where(q._keep, mp.simulate(rng=1)[1], 0)
        w = q._modes(np.sqrt(q._area_lenses / q.patches.fsky.sum() / (1 if sky == "full" else 4 * np.pi / mp.op.box ** 2)))
        assert np.allclose(q._weighted(phi), w * phi, rtol=0, atol=1e-5 * np.abs(w * phi).max()), f


def test_rdn0_error():
    """The error of RDN0 is its scatter for other simulations of the same data: for a quadratic function of one Gaussian number."""
    q = object.__new__(QuadraticLensing)
    q._gradient, q._normalize, q.power = lambda a: a ** 2, lambda g: g, lambda a, b, bands: np.array([a ** 2])
    rng = np.random.default_rng(3)
    for x in (0.5, 1.0, 1.5):
        r = np.array([q.rdn0(x, s) for s in rng.standard_normal((1000, 40))])[..., 0]
        assert np.isclose(r[:, 0].mean(), 4 * x ** 2 - 2, rtol=0, atol=4 * r[:, 0].std() / np.sqrt(1000))
        assert np.isclose(np.mean(r[:, 1] ** 2) / r[:, 0].var(ddof=1), 1, rtol=0, atol=0.2), x


@pytest.mark.parametrize("patch", [False, True])
def test_coarse_pixels(cmb, patch):
    """Lmax beyond the lmax of the data and of their pixels: the products with the noise are on a finer grid.  For a uniform depth the
    kappa-filter is known, and for a patch the product is that with much smaller pixels."""
    lmax, Lmax, x = 100, 200, []
    for nside in (64, 256) if patch else (40,):
        hb = ducc0.healpix.Healpix_Base(nside, "RING")
        th, ph = hb.pix2ang(np.arange(hb.npix())).T
        r = np.arccos(np.clip(np.sin(th) * np.sin(1.1) * np.cos(ph - 2.0) + np.cos(th) * np.cos(1.1), -1, 1))
        h = np.where(r < np.radians(12), np.cos(np.clip(r / np.radians(12), 0, 1) * np.pi / 2) ** 2, 0) if patch else np.ones(len(th))
        noise = CurvedPixelNoise.healpix(nside, lmax, ninv_T=h * hb.pix_area() / (20 * ARCMIN) ** 2, beam_T=gaussian_beam(30.0, lmax), fields="T")
        mp = MAPLensing(spec=cmb, Lmax=Lmax, lmax_unl=Lmax, noise=noise.at_pole((2.0, np.pi / 2 - 1.1)) if patch else noise, cap=patch)
        q = QuadraticLensing(mp, n_patches=4, lmin=5, n1_nodes=1, cg_tol=1e-9)
        a = np.random.default_rng(5).standard_normal((2, len(mp._lidx)))
        a = a[0] + 1j * np.where(np.arange(a.shape[1]) > Lmax, a[1], 0)
        if patch:
            q._setup_local({"ninv": h[mp.noise.sel]})
            x.append(q._local(a, "ninv"))
    if patch:
        err = np.linalg.norm(x[0] - x[1]) / np.linalg.norm(x[1])
        assert err < 0.02, err                                                     # (0.11 with the pixels of the data)
    else:
        p, g = q.patches, a * q._half ** 2
        want = g * q._inv ** 2 * q._modes(p.clkk / (p.clkk + p.N_eff[0]) / p.R_eff[0])
        assert np.allclose(q._normalize(g), want, rtol=0, atol=1e-6 * np.abs(want).max())


def test_finer_grid(cmb):
    """The finer grid has the area of the pixels for a strip, a ring and a disc of a few pixels, on rings of which some are missing and
    in a patch at the pole, and it is used only for rings that do not resolve 2 Lmax."""
    nside, lmax = 32, 50
    hb = ducc0.healpix.Healpix_Base(nside, "RING")
    th, ph = hb.pix2ang(np.arange(hb.npix())).T
    r = np.arccos(np.clip(np.sin(th) * np.sin(1.1) * np.cos(ph - 2.0) + np.cos(th) * np.cos(1.1), -1, 1))
    for use, tol in (((np.abs(th - 1.1) < 0.1) & (np.abs(ph - 2.0) < 0.4), 0.02), ((r > 0.2) & (r < 0.4), 0.01), (r < 0.04, 0.05), (th < 0.3, 0.01)):
        h = use.astype(float)
        noise = CurvedPixelNoise.healpix(nside, lmax, ninv_T=h * hb.pix_area() / (60 * ARCMIN) ** 2, beam_T=gaussian_beam(60.0, lmax), fields="T")
        obs, sel = noise.observed_rings()
        patch = noise.at_pole()
        for n, m in ((noise, h), (obs, h[sel]), (patch, h[patch.sel])):
            q = QuadraticLensing.__new__(QuadraticLensing)
            q.mp = SimpleNamespace(noise=n, nthreads=1, Lmax=130)
            assert abs(np.sum(q._finer_grid({"ninv": m})[1]["ninv"]) / (h.sum() * hb.pix_area()) - 1) < tol
            q.mp.Lmax = 77 if n is noise else 70
            assert q._finer_grid({"ninv": m}) is None
    theta, phi = patch.sky_angles(*patch.angles())
    assert np.allclose(theta, th[patch.sel]) and np.allclose(np.exp(1j * phi), np.exp(1j * ph[patch.sel]))
    # single rings keep their area for any Lmax, also those of a grid with a larger spacing in longitude
    g, ring = maps.GLGrid(64, 32), np.abs(th - np.pi / 2) < 1e-6
    gl = np.repeat(np.arange(33), g.nphi) == 16
    for n, m, area in ((CurvedPixelNoise.gl(64, 32, ninv_T=gl * g.wpix, fields="T"), gl, np.sum(gl * g.wpix)),
                       (CurvedPixelNoise.healpix(nside, lmax, ninv_T=ring * 1.0, fields="T"), ring, ring.sum() * hb.pix_area())):
        for k, x in ((n, m * 1.0), (n.observed_rings()[0], np.ones(m.sum()))):
            for Lmax in (101, 102, 103):
                q.mp = SimpleNamespace(noise=k, nthreads=1, Lmax=Lmax)
                assert abs(np.sum(q._finer_grid({"ninv": x})[1]["ninv"]) / area - 1) < 0.015
    # a strip of many thin rings with few pixels
    t = (np.arange(1600) + 0.5) * np.pi / 1600
    g = dict(theta=t, phi0=np.zeros(1600), nphi=np.full(1600, 128), ringstart=128 * np.arange(1600))
    w = np.repeat(2 * np.pi * np.sin(t) * np.pi / 1600 / 128, 128)
    strip = np.repeat(np.abs(np.arange(1600) - 700) < 10, 128)
    obs = SimpleNamespace(geom={k: v[690 < np.arange(1600)][:19] for k, v in g.items()}, wpix=w[strip])
    obs.geom["ringstart"] = 128 * np.arange(19)
    q.mp = SimpleNamespace(noise=SimpleNamespace(observed_rings=lambda: (obs, strip)), nthreads=1, Lmax=100)
    assert abs(np.sum(q._finer_grid({"ninv": strip * 1.0})[1]["ninv"]) / w[strip].sum() - 1) < 0.01
    # the largest Lmax is that of the quadrature
    for band in (40, 126):
        for thin in (False, True):
            g = maps.GLGrid(band, band // 2, thin=thin)
            assert int(_Rings(g.geom, g.wpix).Lmax) == band // 2
    g = {**g.geom, "nphi": np.full(64, 128, np.uint64), "ringstart": 128 * np.arange(64, dtype=np.uint64)}
    w = np.repeat(ducc0.misc.GL_weights(64, 128), 128)
    for shift, want in ((0, 63), (0.25, 63), (0.5, 63)):
        assert int(_Rings({**g, "phi0": np.arange(64) % 2 * shift * 2 * np.pi / 128}, w).Lmax) == want
    w = np.repeat(ducc0.misc.GL_weights(161, 64), 64)
    g = dict(theta=ducc0.misc.GL_thetas(161), phi0=np.arange(161) % 2 * np.pi / 64, nphi=np.full(161, 64), ringstart=64 * np.arange(161))
    assert int(_Rings(g, w).Lmax) == 63
    # the weights of points at the poles, for rings there
    t = np.linspace(0, np.pi, 9)
    w = np.repeat(2 * np.pi * np.diff(-np.cos(np.r_[0, (t[1:] + t[:-1]) / 2, np.pi])) / 16, 16)
    g = dict(theta=t, phi0=np.zeros(9), nphi=np.full(9, 16), ringstart=16 * np.arange(9))
    assert np.allclose(_Rings(g, w).weights(np.array([0, 1e-9, 0.1, 1.5, 3.1, np.pi - 1e-9, np.pi]), np.ones(7))[1].sum(axis=0), 1)
    points = PatchPixelNoise(th[h > 0], ph[h > 0], lmax, ninv_T=h[h > 0], fields="T", wpix=hb.pix_area())
    q.mp = SimpleNamespace(noise=points, nthreads=1, Lmax=130)
    for q.mp.Lmax in (80, 130):                                                    # (from 2.44 nside, as for rings)
        with pytest.warns(RuntimeWarning, match="resolve"):
            assert q._finer_grid({"ninv": np.ones(points.npix)}) is None
    q.mp.Lmax = 77
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert q._finer_grid({"ninv": np.ones(points.npix)}) is None


def test_rdn0_samples_noise():
    """The noise of the RDN0 in the sample variance of simulated_cov, where each pair is in the RDN0 of two simulations"""
    rng, n, n_rd = np.random.default_rng(4), 6, 2
    e = rng.standard_normal((20000, n))                                           # of the power for the pairs (i, i + 1)
    v = np.var(4 / n_rd * (e + np.roll(e, 1, axis=1)), axis=1, ddof=1).mean()
    assert np.isclose(v, 16 / n_rd * (n - 2) / (n - 1), rtol=0.03)


def test_prior_support(cmb):
    """Lenses without prior power are in the estimate without the kappa-filter alone, with the N0 of the patches."""
    pp = cmb["pp"].copy()
    pp[50:80] = 0
    n, box = 64, np.radians(20.0)
    mp = flat(dict(cmb, pp=pp), np.ones((n, n)), box, 400, 200, 5.0, "T", lmax_unl=500)
    q, k = QuadraticLensing(mp, "cmb", cg_tol=1e-4), QuadraticLensing(mp, "kappa", cg_tol=1e-4)
    x = [q.filter(*mp.simulate(rng=i)[0]) for i in range(100)]
    E = [30, 50, 80, 110]
    P = np.array([2 * q._pair_power(x[i], x[i - 1], E) for i in range(100)])
    assert np.allclose(2 * q._pair_power(x[1], x[0], E, q._gradient(x[1]), q._gradient(x[0])), P[1], rtol=1e-9, atol=0)
    N0 = annular_average(q.patches.N0(), n, box, E, lmax=200)
    err = P.std(0, ddof=1) / np.sqrt(len(P)) / N0
    assert np.all(np.abs(P.mean(0) / N0 - 1) < 3 * err + 0.02) and np.all(err < 0.06), (P.mean(0) / N0, err)
    e = k.estimate(x[0])
    band = (mp.op.t > 51) & (mp.op.t < 78)
    assert np.all(e[band] == 0) and np.any(q.estimate(x[0])[band] != 0)
    with pytest.raises(ValueError, match="response"):
        k.power(e, bands=[52, 78])


def test_checks(cmb):
    n, box = 32, np.radians(20.0)
    mp = flat(cmb, disc(n), box, 150, 100, 5.0, "T", beam=20.0, lmax_unl=200)
    q = QuadraticLensing(mp, n_patches=4)
    x = [q.filter(*mp.simulate(rng=i)[0]) for i in range(3)]
    assert x[0].dtype == np.complex64 and x[0].shape == (1, n, n)
    a, b = q.estimate(x[0], x[1]), q.estimate(x[1], x[0])
    assert np.allclose(a, b, rtol=0, atol=1e-6 * np.abs(a).max())
    s = q.estimate(x[0] + x[1]) - q.estimate(x[0] - x[1])                               # bilinear, up to the tolerance of the filter
    assert np.allclose(s, 4 * a, rtol=0, atol=1e-3 * np.abs(s).max())
    lx, ly = lgrid(n, box)
    assert np.all(a[np.hypot(lx, ly) > 101] == 0)
    with pytest.raises(ValueError, match="bands"):
        q.power(a)
    with pytest.raises(ValueError, match="four"):
        q.rdn0(x[0], x[1:])
    d = q.patches.likelihood_data([10, 50, 101], dl=20, step=50)
    with pytest.raises(ValueError, match="n_data"):
        q.simulated_cov([None] * 8, d, n_rd=2, n_data=1)
    with pytest.raises(ValueError, match="n_rd"):
        q.simulated_cov(x, d)
    with pytest.raises(TypeError, match="LikelihoodData"):
        q.simulated_cov(x, [10, 50])
    for bad in ([0, 50], [50, 102], [50, 10]):
        with pytest.raises(ValueError, match="edges"):
            q.power(a, bands=bad)
    with pytest.raises(ValueError, match="two"):
        q.mean_field(x[:1])
    with pytest.raises(ValueError, match="weights"):
        QuadraticLensing(mp, weights="x")
    with pytest.raises(TypeError, match="MAPLensing"):
        QuadraticLensing(mp.noise)
    iso = MAPLensing(hiphi.Experiment(5.0, 3.0, lmax_T=100), "T", spec=cmb, Lmax=100, lmax_unl=100)
    with pytest.raises(ValueError, match="isotropic"):
        QuadraticLensing(iso)
