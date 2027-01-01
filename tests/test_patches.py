"""Uneven depth in the approximation of independent patches: PatchReconstruction and its likelihood."""
import warnings

import numpy as np
import pytest

import hiphi
from hiphi import maps
from hiphi.iterative import FlatPixelNoise, gaussian_beam
from hiphi.patches import PatchReconstruction, _allocate, _bins
from hiphi.spectra import ARCMIN, camb_spectra

COARSE = dict(dl=10.0, step=20)
EXP = hiphi.Experiment(delta_T=6.0, fwhm=1.4, lmin=20, lmax_T=300, lmax_P=300)


def test_one_patch(cmb):
    """One depth over all the area: the numbers of Reconstruction, for every filter."""
    exp = hiphi.Experiment(delta_T=6.0, fwhm=1.4, lmin=20, lmax_T=100)
    r = hiphi.Reconstruction(exp, "T", spec=cmb, Lmax=100)
    d = r.likelihood_data([8, 60, 101], fsky=0.4, **COARSE)
    s = slice(2, None)
    N1 = {k: r.N1(k, flat=True)[s] for k in ("kappa", "phi")}
    for f in ("kappa", "cmb", "isotropic"):
        p = PatchReconstruction(exp, 0.4, 1.0, "T", f, spec=cmb, Lmax=100)
        assert np.allclose(p.N0()[s], r.N0()[s], rtol=1e-12, atol=0) and np.allclose(p.fsky_eff[s], 0.4, rtol=1e-12, atol=0)
        for norm in ("kappa", "phi"):
            assert np.allclose(p.N0(norm)[s], r.N0(norm)[s], rtol=1e-12, atol=0)
            assert np.allclose(p.N1(norm)[s], N1[norm], rtol=1e-12, atol=1e-12 * N1[norm].max())
        if f == "cmb":                                                                    # (the others have the same code)
            continue
        x = p.likelihood_data([8, 60, 101], **COARSE)
        for a in ("windows", "cov", "N1", "dN1_dkk", "dgrad_dkk", "cov_cmb", "cov_cmb_same_sky"):
            u, v = getattr(x, a)[..., x.edges[0] if a == "N1" else 0:], getattr(d, a)[..., x.edges[0] if a == "N1" else 0:]
            assert np.allclose(u, v, rtol=0, atol=1e-9 * np.abs(v).max()), (f, a)
        assert np.allclose(x.variance[s], d.variance[s], rtol=1e-12, atol=0)
        assert np.allclose(x.dcmb["TT"], d.dcmb["TT"], rtol=0, atol=1e-9 * np.abs(d.dcmb["TT"]).max())


def test_weights(cmb):
    """The weights of the filters at high and low signal-to-noise ratio, and the variance against the ideal weights."""
    f, v = np.array([0.02, 0.1, 0.1, 0.2]), np.array([0.05, 1.0, 5.0, 40.0])
    e = hiphi.Experiment(delta_T=5.0, fwhm=1.4, lmin=20, lmax_T=600, lmax_P=600)
    k, c = (PatchReconstruction(e, f, v, "EB", x, spec=cmb, Lmax=600) for x in ("kappa", "cmb"))
    C, N = k.clkk, k.N0_local
    ideal = C / np.where(C > 0, C + N, 1)
    s = slice(10, 601)
    var = lambda w: np.sum(f[:, None] * w ** 4 * (C + N) ** 2, axis=0)[s] / np.sum(f[:, None] * w ** 2, axis=0)[s] ** 2
    best, a, b = var(ideal), var(k.w), var(c.w)
    assert np.all(best <= a * (1 + 1e-12)) and np.all(a < 1.04 * best) and np.max(b / best) > 1.5
    assert np.allclose(k.variance(n1=False)[s], 2 * a / (2 * np.arange(601) + 1)[s], rtol=1e-12, atol=0)
    # noise dominated: both weight by the response; signal dominated: the same weight everywhere
    z = 1e-4 * cmb["pp"]
    low = PatchReconstruction(e, f, v, "EB", "kappa", spec=dict(cmb, pp=z), Lmax=600)
    assert np.allclose(low.w[:, s] / low.w[:1, s], c.w[:, s] / c.w[:1, s], rtol=0.01, atol=0)
    high = PatchReconstruction(e, f, v, "EB", "kappa", spec=dict(cmb, pp=1e6 * cmb["pp"]), Lmax=600)
    assert np.allclose(np.average(high.w[:, 40:91], axis=1), 1, rtol=0, atol=2e-3)         # the mean of R / R_eff over Leff
    # more area with less noise is never worse, and a shallow area with little information hardly matters
    more = PatchReconstruction(e, [*f, 0.3], [*v, 1e4], "EB", "kappa", spec=cmb, Lmax=600)
    assert np.allclose(more.variance(n1=False)[s], k.variance(n1=False)[s], rtol=0.01, atol=0)


def test_apodized_mask(cmb):
    """The variance and the effective area for a mask that is 1 over most of the area, against the sum over the pixels."""
    x = (np.arange(200) + 0.5) / 100 - 1
    r = np.hypot(x, x[:, None])
    L = np.arange(301)
    for width, hits in ((0.04, np.ones_like(r)), (0.15, np.exp(-1.5 * r ** 2))):
        m = np.sin(0.5 * np.pi * np.clip((0.95 - r) / width, 0, 1)) ** 2
        v = np.where(m > 0, 1 / hits, 1.0)
        v /= np.sum(m ** 2 * v) / np.sum(m ** 2)
        p = PatchReconstruction.from_maps(EXP, v, m, "T", "isotropic", spec=cmb, Lmax=300)
        assert np.isclose(p.fsky_eff[100], np.mean(m ** 4) ** 2 / np.mean(m ** 8), rtol=0.01, atol=0) and len(p) <= 35
        N0 = [np.real(hiphi.Reconstruction(hiphi.Experiment(6.0 * np.sqrt(a), 1.4, lmin=20, lmax_T=300), est=p._rec(0).est, spec=cmb, Lmax=300).N0())
              for a in (0.5, 1.0, 1.5)]                                                       # quadratic in v
        c = np.polynomial.polynomial.polyfit((0.5, 1.0, 1.5), N0, 2)
        P = sum((m ** 8 * v ** k).mean() * a for k, a in enumerate((p.clkk ** 2 + 2 * p.clkk * c[0] + c[0] ** 2, 2 * (p.clkk + c[0]) * c[1],
                2 * (p.clkk + c[0]) * c[2] + c[1] ** 2, 2 * c[1] * c[2], c[2] ** 2)))
        s = slice(10, 301)
        assert np.allclose(p.variance(n1=False)[s], (2 * P / np.mean(m ** 4) ** 2 / (2 * L + 1))[s], rtol=0.01, atol=0)
        # the noise of the masked maps, for the covariance of the CMB spectra
        assert np.allclose(p._mean_rec().exp.noise(300)[0][20:301], EXP.noise(300)[0][20:301], rtol=1e-10, atol=0)
        # the same mask in the noise of the optimal filters, with many more groups
        a, b = (PatchReconstruction.from_maps(EXP, v, m, "T", "kappa", spec=cmb, Lmax=300, n_patches=n) for n in (32, 300))
        assert np.allclose(a.area[s], b.area[s], rtol=2e-3, atol=0) and np.allclose(a.N0()[s], b.N0()[s], rtol=5e-3, atol=0)


def test_isotropic_filter(cmb):
    """A fixed filter of masked maps: the moments of the mask and the depth over the pixels."""
    rng = np.random.default_rng(1)
    m, v = np.where(rng.uniform(size=5000) < 0.4, rng.uniform(size=5000), 0), np.exp(0.8 * rng.normal(size=5000))
    v /= np.mean(m ** 2 * v) / np.mean(m ** 2)
    p = PatchReconstruction.from_maps(EXP, v, m, "T", "isotropic", spec=cmb, Lmax=300, n_patches=100)
    r = hiphi.Reconstruction(EXP, "T", spec=cmb, Lmax=300)
    s = slice(2, None)
    assert np.allclose(p.N0()[s], r.N0(depth=maps.depth_moments(v, m))[s], rtol=2e-3, atol=0)
    assert np.allclose(p.area[s], np.mean(m ** 4), rtol=1e-10, atol=0)
    assert np.allclose(p.fsky_eff[s], np.mean(m ** 4) ** 2 / np.mean(m ** 8), rtol=0.02, atol=0)
    assert len(p.nodes) == 1 and np.isclose(p.fsky.sum(), np.mean(m > 0)) and np.array_equal(p.index >= 0, m > 0)
    assert np.allclose(p.R, p.R[:1])
    rel = lambda x: np.real(hiphi.Reconstruction(hiphi.Experiment(6.0 * np.sqrt(x), 1.4, lmin=20, lmax_T=300), est=r.est, spec=cmb, Lmax=300).N0())
    i = rng.choice(np.flatnonzero(m), 40)
    want = np.sum([m[j] ** 8 * (p.clkk + rel(v[j])) ** 2 for j in i], axis=0)
    got = np.sum([p.w[p.index[j]] ** 4 * (p.clkk + p.N0_local[p.index[j]]) ** 2 for j in i], axis=0)
    assert np.allclose(got[s], want[s], rtol=0.1, atol=0)


@pytest.mark.parametrize("filter", ["kappa", pytest.param("cmb", marks=pytest.mark.medium)])
def test_model(cmb, filter):
    """The linear corrections averaged over the patches, against the response and N1 of the estimators of each patch for another cosmology."""
    f, v = np.array([0.1, 0.2, 0.1]), np.array([0.05, 1.0, 8.0])
    p = PatchReconstruction(hiphi.Experiment(delta_T=20.0, fwhm=1.4, lmin=20, lmax_T=120), f, v, "T", filter, spec=cmb, Lmax=100, n1_nodes=3)
    d = p.likelihood_data([8, 40, 101])
    assert p.nodes == [0, 1, 2]
    other = camb_spectra(3000, omch2=0.1244, H0=66.6)
    tot = np.zeros(101)
    for i in range(3):
        r = p._rec(i)
        q = hiphi.Reconstruction(r.exp, est=r.est, spec=other, Lmax=100)
        g = np.divide(q.response(), r.response(), out=np.zeros(101), where=r.response() > 0) ** 2
        tot += f[i] * p.w[i] ** 2 * g * (other["kk"][:101] + q.N1(flat=True))
    want = d.bin(tot / np.where(p.area > 0, p.area, 1) - d.N1)
    got = d.theory(other["kk"], other)
    assert np.allclose(got, want, rtol=2e-3, atol=0)
    assert np.all(np.abs(d.bin(other["kk"]) - want) > 3 * np.abs(got - want))
    N1 = [p._rec(i).N1(flat=True) for i in range(3)]
    assert np.allclose(d.N1, p.average(N1), rtol=1e-10, atol=1e-10 * d.N1.max())
    P = [f[i] * p.w[i] ** 4 * (p.clkk + p.N0_local[i] + N1[i]) ** 2 for i in range(3)]
    assert np.allclose(p.variance()[8:], 2 * sum(P)[8:] / p.area[8:] ** 2 / (2 * np.arange(8, 101) + 1), rtol=1e-10, atol=0)
    # fewer depths for N1, and a template from a function of the reconstructions
    one = PatchReconstruction(p.exp, f, v, "T", filter, spec=cmb, Lmax=100, n1_nodes=1)
    assert np.allclose(one.N1()[8:], d.N1[8:], rtol=0, atol=0.02 * d.clkk[8:].max()) and np.allclose(one.N0(), p.N0())
    assert np.allclose(p.average(lambda r: np.real(r.N0())), p.N0(), rtol=1e-12, atol=0)


def test_from_noise(cmb):
    """The patches of a pixel-noise model: areas, information and beams, with T and P of different depth and a mask."""
    n, box, lmax = 64, np.radians(20.0), 300
    rng = np.random.default_rng(3)
    mask = np.zeros((n, n))
    mask[8:50, 5:60] = 1
    hT, hP = mask * np.exp(rng.normal(size=(n, n))), mask * np.exp(rng.normal(size=(n, n)))
    px = (box / n) ** 2
    bT, bP = gaussian_beam(10.0, lmax, lmin=30), gaussian_beam(5.0, lmax)
    noise = FlatPixelNoise(n, box, lmax, ninv_T=hT * px / (10 * ARCMIN) ** 2,
                          ninv_P=(1.5 * hP * px / (14 * ARCMIN) ** 2, 0.5 * hP * px / (14 * ARCMIN) ** 2),
                           beam_T=bT, beam_P=bP, fields="TEB")
    p = PatchReconstruction.from_noise(noise, n_patches=200, spec=cmb, Lmax=100)
    assert np.isclose(p.fsky.sum() * 4 * np.pi, mask.sum() * px) and np.array_equal(p.index >= 0, mask > 0)
    assert 150 < len(p) <= 200 and p.exp.lmin == 30 and p.exp.lmin_pol == 2
    l = 200
    for i, (h, dT, b) in enumerate(((hT, 10, bT), (hP, 14, bP))):
        N = (p.exp.N_T, p.exp.N_P)[i][l] * p.depth[:, i]                                # of the patches
        q = rng.choice(np.flatnonzero(mask))
        same = p.index.ravel() == p.index.ravel()[q]
        assert np.isclose(1 / N[p.index.ravel()[q]], np.mean(h.ravel()[same]) * b[l] ** 2 / (dT * ARCMIN) ** 2)
        assert np.isclose(np.sum(p.fsky / N), np.sum(h) * px / (4 * np.pi) * b[l] ** 2 / (dT * ARCMIN) ** 2)
    # fewer multipoles
    q = PatchReconstruction.from_noise(noise, n_patches=20, lmin=40, lmax=250, spec=cmb, Lmax=100)
    r = PatchReconstruction.from_noise(noise, n_patches=20, spec=cmb, Lmax=100)
    assert (q.exp.lmin, q.exp.lmin_pol, q.exp.lmax_T, q.exp.lmax_P) == (40, 40, 250, 250) and np.all(q.N0()[2:] > 1.05 * r.N0()[2:])
    # a uniform depth is one patch, and T alone where there is no polarization
    u = FlatPixelNoise(n, box, lmax, ninv_T=np.full((n, n), px), ninv_P=mask * px, fields="TEB")
    p = PatchReconstruction.from_noise(u, spec=cmb, Lmax=100)
    assert len(p) == 2 and np.sum(np.isinf(p.depth)) == 1
    with pytest.raises(ValueError, match="optimal"):
        PatchReconstruction.from_noise(u, "isotropic", spec=cmb)


def test_from_maps(cmb):
    """A mask that multiplies the inverse variance, for the optimal filters, with pixels of different area and T and P of different depth."""
    rng = np.random.default_rng(5)
    m, v, w = rng.uniform(size=400) * (rng.uniform(size=400) < 0.5), np.exp(rng.normal(size=(2, 400))), 1e-3 * rng.uniform(1, 2, size=400)
    e = hiphi.Experiment(delta_T=10.0, fwhm=5.0, lmin=20, lmax_T=200, lmax_P=200)
    p = PatchReconstruction.from_maps(e, tuple(v), m, "TEB", "kappa", wpix=w, n_patches=300, spec=cmb, Lmax=60)
    assert len(p) > 100 and np.isclose(p.fsky.sum(), w @ (m > 0) / (4 * np.pi))
    assert np.allclose(p.fsky @ (1 / p.depth), (w * m / v).sum(axis=1) / (4 * np.pi), rtol=1e-12, atol=0)
    i = np.flatnonzero(m)[7]
    same = p.index == p.index[i]
    assert np.allclose(1 / p.depth[p.index[i]], (w * m / v)[:, same].sum(axis=1) / w[same].sum(), rtol=1e-12, atol=0)
    # the options of the estimator reach all the depths
    kw = dict(weights="shear", weights_kw=dict(sources="src"), spec=cmb, Lmax=60)
    a, b = PatchReconstruction(e, 0.3, 4.0, "T", "cmb", **kw), hiphi.Reconstruction(hiphi.Experiment(20.0, 5.0, lmin=20, lmax_T=200), "T", **kw)
    assert np.allclose(a.N0()[2:], b.N0()[2:], rtol=1e-9, atol=0)


def test_grouping(cmb):
    """The patches of maps of the depths of T and P, some with one of them only."""
    e = hiphi.Experiment(delta_T=5.0, fwhm=1.4, lmin=30, lmax_T=60, lmax_P=120)
    kw = dict(fields="TEB", spec=cmb, Lmax=200, Leff=(20, 60))
    for v in ([[1.0, np.inf], [np.inf, 1.0]], [[1.0, 100.0], [100.0, 1.0]]):
        v = np.array(v)
        a = PatchReconstruction.from_maps(e, tuple(np.repeat(v, 50, axis=0).T), np.ones(100), n_patches=8, **kw)
        b = PatchReconstruction(e, [0.5, 0.5], v, **kw)
        assert len(a) == 2
        for x in ("N0", "area"):
            x, y = ((getattr(p, x)() if x == "N0" else p.area)[2:] for p in (a, b))
            assert np.allclose(x, y, rtol=1e-9, atol=0)
    # few pairs of depths have a patch each, for any ratios, and pixels without noise in one field but no data in all are left out
    v = np.array([[0.1, 3.0], [3.0, 0.1], [0.4, 12.0], [12.0, 0.4]])
    a = PatchReconstruction.from_maps(e, tuple(np.repeat(v, 25, axis=0).T), np.ones(100), n_patches=8, **kw)
    assert np.allclose(np.sort(a.depth, axis=0), np.sort(v, axis=0), rtol=1e-12, atol=0) and np.allclose(a.fsky, 0.25)
    rng = np.random.default_rng(1)
    a = PatchReconstruction.from_maps(e, tuple(np.exp(rng.normal(size=(2, 2000)))), np.ones(2000), n_patches=30, **kw)
    assert 20 <= len(a) <= 40 and np.isclose(a.fsky.sum(), 1)
    a = PatchReconstruction.from_maps(e, np.array([1.0, np.inf]), np.ones(2), **{**kw, "fields": "T"})
    assert np.array_equal(a.index, [0, -1]) and np.allclose(a.fsky, 0.5) and np.allclose(a.depth, 1)
    for bad in (np.nan, -np.inf):
        with pytest.raises(ValueError, match="var must be positive"):
            PatchReconstruction.from_maps(e, np.array([1.0, bad]), np.ones(2), **{**kw, "fields": "T"})
    # also for T over a large area and P with a few depths in a small part of it, where the T alone needs one patch
    v = np.ones((2, 7000))
    v[1] = np.inf
    v[1, :490] = np.repeat([0.04, 0.1, 0.25, 0.5, 1, 2, 4], 70)
    a = PatchReconstruction.from_maps(e, tuple(v), np.ones(7000), n_patches=8, **kw)
    assert len(a) == 8 and np.allclose(np.sort(a.depth[:, 1])[:-1], [0.04, 0.1, 0.25, 0.5, 1, 2, 4], rtol=1e-12, atol=0)
    v[1, :490] = np.exp(rng.normal(size=490))                                          # and gives the rest to the others
    a = PatchReconstruction.from_maps(e, tuple(v), np.ones(7000), n_patches=8, **kw)
    assert 7 <= len(a) <= 9 and np.isinf(a.depth[:, 1]).sum() == 1
    # one array for T and P; the depth of a field that is not used makes no patches
    v = np.array([np.ones(200), np.exp(rng.normal(size=200))])
    a = PatchReconstruction.from_maps(e, v, np.ones(200), n_patches=8, **kw)
    assert len(a) == 8 and np.isclose(a.fsky @ (1 / a.depth[:, 1]), np.mean(1 / v[1]), rtol=1e-12, atol=0)
    for f in ("kappa", "isotropic"):
        assert len(PatchReconstruction.from_maps(e, v, np.ones(200), "T", f, spec=cmb, Lmax=100, Leff=(20, 60))) == 1


@pytest.mark.medium
def test_coverage(cmb):
    """T or P alone have their own N1."""
    e = hiphi.Experiment(delta_T=5.0, fwhm=1.4, lmin=30, lmax_T=60, lmax_P=120)
    kw = dict(fields="TEB", spec=cmb, Lmax=200, Leff=(20, 60))
    v = np.array([[1.0, np.inf], [2.0, np.inf], [np.inf, 1.0], [np.inf, 2.0]])
    p = PatchReconstruction(e, [0.1] * 4, v, n1_nodes=1, **kw)
    assert len(p.nodes) == 2 and {i < 2 for i in p.nodes} == {True, False} and np.array_equal(p._hat.sum(axis=1), np.ones(4))
    # N1 for the mean depth, of T and P together, is not between those of the areas with one of them
    s, N1 = slice(10, 201), np.real(p._mean_rec().N1(flat=True))
    assert np.allclose(p._mean_N1()[s], N1[s], rtol=1e-9, atol=1e-9 * N1.max())
    # beyond the reach of T, L > 2 lmax_T, there are still the lenses from P
    d = PatchReconstruction(e, [0.1, 0.1], v[[0, 2]], **kw).likelihood_data([20, 100, 150, 201], **COARSE)
    assert np.all(d.cov.diagonal() > 0) and np.allclose(d.windows.sum(axis=1), 1)


def test_n1_depths(cmb):
    """The depths for N1 have the area that dominates at high L, though it is negligible at low L."""
    e = hiphi.Experiment(delta_T=5.0, fwhm=1.4, lmin=30, lmax_T=1500, lmax_P=1500)
    kw = dict(fields="EB", spec=cmb, Lmax=1500)
    f, v = np.array([0.001, 0.02, 0.03, 0.05]), np.array([0.04, 2.0, 4.0, 6.0])
    p = PatchReconstruction(e, f, v, n1_nodes=3, **kw)
    assert p.share[0, 60] < 0.05 and p.share[0, 1500] > 0.5 and 0 in p.nodes and len(p.nodes) == 3
    assert PatchReconstruction(e, f[:2], v[:2], n1_nodes=2, **kw).nodes == [0, 1]
    # different ratios of the depths of T and P have their own
    v = np.array([[10.0, 1.0], [10.0, 10.0], [0.1, 3.0], [10.0, 3.0]])
    q = PatchReconstruction(e, [0.01, 0.01, 0.06, 0.01], v, n1_nodes=2, **dict(kw, fields="TEB"))
    assert 2 in q.nodes and np.allclose(q._hat.sum(axis=1), 1) and np.array_equal(q._hat[2], np.array(q.nodes) == 2)
    with warnings.catch_warnings():                                                    # patches without noise
        warnings.simplefilter("error")
        for v in ([0, 1, 2, 3], [[0, 1], [1, 0], [0, 0], [1, 1]]):
            assert len(PatchReconstruction(e, [0.02] * 4, v, n1_nodes=2, **dict(kw, fields="TEB")).nodes) >= 2
    # a smooth function of the depth is interpolated
    x = np.log(p.R_eff)
    assert np.allclose(p._hat @ x[p.nodes], x, rtol=1e-12, atol=0)


def test_errors(cmb):
    ok = dict(exp=EXP, fsky=[0.1, 0.2], depth=[1.0, 2.0], fields="T", spec=cmb, Lmax=100)
    for kw, match in ((dict(fsky=[0.5, 0.6]), "fsky"), (dict(fsky=[0.1, -0.1]), "fsky"), (dict(depth=[1.0, 2.0, 3.0]), "depth"),
                      (dict(filter="x"), "filter"),
                      (dict(mask=[1.0, 0.5]), "mask"), (dict(Leff=(0, 90)), "Leff"), (dict(Leff=40), "Leff"),
                      (dict(n1_nodes=0), "n1_nodes"), (dict(n1_nodes=2.5), "n1_nodes"),
                      (dict(curl=True), "lensing"), (dict(depth=[1.0, np.inf]), "depth")):
        with pytest.raises(ValueError, match=match):
            PatchReconstruction(**{**ok, **kw})
    p = PatchReconstruction(**ok)
    with pytest.raises(ValueError, match="shape"):
        p.average(np.ones(5))
    with pytest.raises(ValueError, match="var"):
        PatchReconstruction.from_maps(EXP, np.zeros(5), np.ones(5), spec=cmb)
    with pytest.raises(TypeError, match="fsky"):
        p.likelihood_data([8, 101], fsky=0.4)


def test_groups(cmb):
    """Groups without weight, and parts with very different weights.  Patches with the same response for different depths each have
    their N1."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert len(np.unique(_bins(np.arange(5.0), np.array([1.0, 0.5, 0, 0, 0]), 3))) == 3
        assert list(_allocate(4, [1e20, 1.0, 1.0], [9, 9, 9])) == [4, 1, 1]
    e = hiphi.Experiment(6.0, 1.4, lmin=2, lmax_T=100, lmax_P=100)
    p = PatchReconstruction(e, [0.1] * 4, [[1, 1], [1, 1], [1, np.inf], [2, np.inf]], "TEB", spec=cmb, Lmax=100, n1_nodes=2)
    assert np.allclose(p._hat.sum(axis=1), 1) and np.all(p._hat.sum(axis=0) > 0)
    # lenses only below the multipoles Leff
    spec = dict(cmb, pp=np.where(np.arange(len(cmb["pp"])) == 30, 0, cmb["pp"]))
    p = PatchReconstruction(hiphi.Experiment(6.0, 1.4, lmin=2, lmax_T=60), [0.1] * 4, [1, 2, 3, 4], "T", spec=spec, Lmax=30)
    d = p.likelihood_data([2, 15, 30], **COARSE)
    assert 0 < d.fsky <= 0.4 and np.allclose(p._hat.sum(axis=1), 1) and np.all(np.isfinite(d.cov_cmb))
