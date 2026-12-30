"""Estimators whose legs come from different data maps (Leg.data: one filter for each map, N0 from the covariances of the
maps): brute-force matrices, equivalent estimators of a single map, Reconstruction(exp_grad=...), crosses of
reconstructions of different maps, and simulations."""
import warnings

import numpy as np
import pytest
import test_dense as td

import hiphi
from hiphi import estimators as E
from hiphi import flatsky, maps


def _q01(est, dofs, Lmax):
    """Q[L, Lmax + M, i, j] with xbar_LM = sum_ij u_i Q_ij v_j for the data maps u (0) and v (1)."""
    n = dofs.n
    grid = maps.GLGrid(2 * est.lmax + Lmax, max(est.lmax, Lmax) + 4, nthreads=1)
    sky = [dofs.packed(e) for e in np.eye(n)]
    Q = np.zeros((Lmax + 1, 2 * Lmax + 1, n, n), complex)
    for i in range(n):
        for j in range(n):
            Q[:, :, i, j] = maps.qe_alm(est, *zip(sky[i], sky[j]), Lmax=Lmax, grid=grid)
    return Q


def test_two_maps_dense(lmax=3, Lp=4, tol=1e-9):
    """Response, N0 with four different covariances and N1 of estimators of two maps, against matrices."""
    rng = np.random.default_rng(5)
    Cw, C0, C1, Cresp, S = (td.rand_teb(lmax, rng) for _ in range(5))
    F = np.array([E.inverse_filter(C, 2, lmax, lmax) for C in (C0, C1)])
    F[1, lmax] = 0                                                       # the second map ends earlier
    x = E.lensing(lmax, Cw, F, "TEB")
    y = E.quadratic(lmax, Cw, F[::-1], "lens", pairs="TE,EB", symmetrize=True)
    # <X_i X_j> of the two maps: a common sky plus noise that is partly common
    Ct = np.array([[S + C0, S + 0.3 * C0], [S + 0.3 * C0, S + C1]])
    dense = td.Dense(lmax, S, Cresp, Lp)
    d, Lmax = dense.dofs, dense.Lmax
    Cd = np.block([[d.cov(Ct[i, j]) for j in range(2)] for i in range(2)])
    n = d.n
    L, clpp = np.arange(1, Lmax + 1), np.array([0, 1.0, 0.5, 0.2, 0.1])
    q = {}
    for k, e in (("x", x), ("y", y)):
        q01 = _q01(e, d, Lmax)
        qt = np.swapaxes(q01, 2, 3)
        J = np.zeros(q01.shape[:2] + (2 * n, 2 * n), complex)
        J[:, :, :n, n:], J[:, :, n:, :n] = q01 / 2, qt / 2
        q[k] = J
        dense._Q[id(e)] = ((q01 + qt) / 2, 0.0)                          # both maps with the same sky
    for a, b in (("x", "x"), ("x", "y"), ("y", "y")):
        ea, eb = {"x": x, "y": y}[a], {"x": x, "y": y}[b]
        fb = hiphi.FullSkyBiases(ea, eb, Ct, Cresp, Lmax)
        N0d = td.m_stats(2 * np.einsum("lmij,jk,lmkn,ni->lm", q[a], Cd, np.conj(q[b]), Cd, optimize=True), Lmax)[0]
        assert np.abs(fb.N0u()[L] - N0d[L]).max() < tol * np.abs(N0d[L]).max()
        N1d = td.m_stats(dense.N1u(ea, eb, clpp), Lmax)[0]
        assert np.abs(fb.N1u_exact(clpp, Lpmax=Lp)[L] - N1d[L]).max() < tol * np.abs(N1d[L]).max()
        R = td.m_stats(dense.response(ea)[0], Lmax)[0]
        assert np.abs(fb.response()[1:Lp + 1] - R[1:Lp + 1]).max() < tol * np.abs(R[1:Lp + 1]).max()


@pytest.fixture(scope="module")
def exps():
    return (hiphi.Experiment(delta_T=6.0, fwhm=1.4, lmin=30, lmax_T=600, lmax_P=600),
            hiphi.Experiment(delta_T=6.0, fwhm=1.4, lmin=50, lmax_T=400, lmax_P=500),
            hiphi.Experiment(delta_T=20.0, fwhm=4.0, lmin=30, lmax_T=600, lmax_P=600))


def _absorbed(est):
    """The same estimator of a single map with the filters of the maps absorbed into the legs."""
    leg = lambda g: E.Leg(g.s, est.cW(g))
    return E.Estimator([E.Term(leg(t.A), leg(t.B), t.h) for t in est.terms],
                       np.broadcast_to(np.eye(3), (est.lmax + 1, 3, 3)), est.field)


@pytest.mark.medium
def test_gradient_leg_cut(cmb):
    """One map with a lower cut of the gradient leg: every bias of the equivalent estimator with a single filter."""
    e0 = hiphi.Experiment(delta_T=6.0, fwhm=1.4, lmin=30, lmax_T=300, lmax_P=300)
    e1 = hiphi.Experiment(delta_T=6.0, fwhm=1.4, lmin=50, lmax_T=200, lmax_P=250)
    Ls = [60, 150, 350]
    for fields in ("T", "TEB"):
        r = hiphi.Reconstruction(e0, fields, spec=cmb, Lmax=400, exp_grad=e1)
        assert r.lmax == 300 and r.Ctot.shape == (2, 2, 301, 3, 3) and np.array_equal(r.Ctot[0, 1], r.Ctot[0, 0])
        s = hiphi.Reconstruction(e0, spec=cmb, Lmax=400, est=_absorbed(r.est))
        assert np.allclose(r.response(), s.response(), rtol=1e-10, atol=0)
        assert np.allclose(r.N0()[1:], s.N0()[1:], rtol=1e-10, atol=0)
        assert np.allclose(r.flat.N0u(Ls), s.flat.N0u(Ls), rtol=1e-10) and np.allclose(
            r.flat.response(Ls), s.flat.response(Ls), rtol=1e-10)
        kw = dict(beta_max=np.radians(5), rk=np.radians(4))          # (both truncated alike)
        assert np.allclose(r.N1(flat=True, **kw), s.N1(flat=True, **kw), rtol=1e-8, atol=0)
        assert np.allclose(r.N2(Ls, dl=40.0), s.N2(Ls, dl=40.0), rtol=1e-8)
    assert np.allclose(r.N2_M(Ls), s.N2_M(Ls), rtol=1e-8)
    sky = maps.gaussian_alm(s.Ctot, rng=1)
    a = maps.qe_alm(s, *sky)
    assert np.allclose(maps.qe_alm(r, *sky), a, rtol=0, atol=1e-10 * np.abs(a).max())
    # both estimators of a symmetrized pair have the same response, as one map
    m = hiphi.Reconstruction(e0, "T", spec=cmb, Lmax=400, exp_grad=e1, symmetrize=True)
    p, q = (hiphi.Reconstruction(a, "T", spec=cmb, Lmax=400, exp_grad=b) for a, b in ((e0, e1), (e1, e0)))
    assert np.allclose(m.response(), (p.response() + q.response()) / 2, rtol=1e-11, atol=0)
    # equal cuts: the usual estimator, also hardened
    u = hiphi.Reconstruction(e0, "T", spec=cmb, Lmax=400)
    v = hiphi.Reconstruction(e0, "T", spec=cmb, Lmax=400, exp_grad=e0)
    assert np.allclose(u.N0(), v.N0(), rtol=1e-12) and np.allclose(
        u.hardened(("src", "amp")).N0()[2:], v.hardened(("src", "amp")).N0()[2:], rtol=1e-9)
    h = m.hardened("src")
    assert np.abs(h.response("src")[2:350] / m.response("src")[2:350]).max() < 1e-8


def test_noise_of_maps(cmb, exps):
    """The noise common to the maps, in one estimator and between two, RDN0, and arguments that must be refused."""
    e0, _, e2 = exps
    kw = dict(spec=cmb, Lmax=700)
    with pytest.raises(ValueError, match="noise that they have in common"):
        hiphi.Reconstruction(e0, "T", exp_grad=e2, **kw)
    with pytest.raises(ValueError, match="two data maps"):
        hiphi.Reconstruction(e0, "T", noise_cross=0, **kw)
    r = hiphi.Reconstruction(e0, "TEB", exp_grad=e2, noise_cross=0, **kw)
    N = e0.noise(600)
    assert np.allclose(r.Ctot[0, 1], r.Clen, rtol=1e-14)
    assert np.allclose(r.Ctot[1, 1][:, 0, 0] - r.Clen[:, 0, 0], e2.noise(600)[0], rtol=1e-6)
    c = hiphi.Reconstruction(e0, "TEB", exp_grad=e2, noise_cross=N, **kw)
    assert np.allclose(c.Ctot[0, 1], c.Ctot[0, 0], rtol=1e-14) and not np.allclose(c.N0(), r.N0(), rtol=0.01)
    # RDN0 for data with the model spectra, as an array and by pairs of maps
    d = {(i, j): {k: r.Ctot[i, j][:, a, b] for k, a, b in (("TT", 0, 0), ("EE", 1, 1), ("BB", 2, 2), ("TE", 0, 1))}
         for i, j in ((0, 0), (0, 1), (1, 1))}
    assert np.allclose(r.RDN0(r.Ctot), r.N0(), rtol=1e-12) and np.allclose(r.RDN0(d), r.N0(), rtol=1e-12)
    assert np.allclose(r.flat.RDN0u([300], d), r.flat.N0u([300], dl=1.0), rtol=1e-10)
    with pytest.raises(ValueError, match="missing the spectra of the maps"):
        r.RDN0({k: v for k, v in d.items() if k != (0, 1)})
    with pytest.raises(ValueError, match="keys are pairs"):
        r.RDN0({**d, (0, 2): d[0, 0]})
    # crosses: independent noise leaves the lensed spectra alone; the N1 does not depend on the noise
    a, b = hiphi.Reconstruction(e0, "T", **kw), hiphi.Reconstruction(e2, "T", **kw)
    with pytest.raises(ValueError, match="noise_cross=0"):
        a.cross(b)
    x = a.cross(b, noise_cross=0)
    ref = hiphi.FullSkyBiases(a.est, b.est, a.Clen, a.Cresp, 700, Cperp=a.Cperp).N0u() / (a.response() * b.response())
    L = np.arange(2, 701)
    assert np.allclose(x.N0(norm="phi")[L], ref[L].real, rtol=1e-12)
    s = a.cross(a, noise_cross=0)                                        # two splits
    assert s.separate_maps and np.all(s.N0()[L] < a.N0()[L])
    assert np.allclose(a.cross(a).N0(), a.N0(), rtol=1e-12) and not a.cross(a).separate_maps
    t = a.cross(r, noise_cross={(0, 0): None, (0, 1): 0})                # the first map of r is that of a
    assert t.Ctot.shape == (1, 2, 601, 3, 3) and np.allclose(t.Ctot[0, 0], a.Ctot) and np.allclose(t.Ctot[0, 1], a.Clen)
    assert np.all(np.isfinite(x.N2_M([100, 300]))) and np.all(np.isfinite(x.N2([100, 300], dl=40.0)))
    with pytest.raises(ValueError, match="Ctot"):
        a.bispectrum(b)
    with pytest.raises(NotImplementedError):
        r.bispectrum()
    with pytest.raises(ValueError, match="uses 2 data maps"):
        hiphi.Reconstruction(e0, est=r.est, **kw)
    with pytest.raises(ValueError, match="Leg.data"):
        E.Estimator([E.Term(E.Leg(0, {0: np.ones(5)}, 1), E.Leg(0, {0: np.ones(5)}), np.ones(9))], np.zeros((5, 3, 3)))


def test_maps_simulations(cmb):
    """Gaussian skies of two maps: N0 from the power of the estimates, and mc_rdn0 (full sky and flat box)."""
    e0 = hiphi.Experiment(delta_T=30.0, fwhm=20.0, lmin=2, lmax_T=60, lmax_P=60)
    e1 = hiphi.Experiment(delta_T=60.0, fwhm=30.0, lmin=2, lmax_T=60, lmax_P=50)
    r = hiphi.Reconstruction(e0, "TEB", spec=cmb, Lmax=80, exp_grad=e1, noise_cross=0)
    C = r.Ctot
    rng = np.random.default_rng(3)
    grid = maps.GLGrid(2 * 60 + 80, 80, thin=True)
    sims = [maps.gaussian_alm(C, rng=rng) for _ in range(40)]
    t01 = np.mean([maps.alm_power(s[0][0], s[0][1]) for s in sims], axis=0)
    assert abs(np.mean(t01[10:] / C[0, 1, 10:, 0, 0]) - 1) < 0.02
    P = np.mean([maps.alm_power(r.normalize(maps.qe_alm(r, *s, Lmax=80, grid=grid))) for s in sims], axis=0)
    L = np.arange(2, 81)
    chi = (P[L] / r.N0()[L] - 1) * np.sqrt((2 * L + 1) * len(sims) / 2)
    assert abs(np.sum(chi) / np.sqrt(len(L))) < 4 and abs(np.mean(chi ** 2) - 1) < 0.8
    rd, err = maps.mc_rdn0(r, sims[0], [(sims[2 * i + 1], sims[2 * i + 2]) for i in range(8)], grid=grid)
    d = {(i, j): {k: maps.alm_power(sims[0][a][i], sims[0][b][j]) for k, a, b in (
        ("TT", 0, 0), ("EE", 1, 1), ("BB", 2, 2), ("TE", 0, 1))} for i in range(2) for j in range(2)}
    assert abs(np.mean(rd[10:70] / r.RDN0(d)[10:70]) - 1) < 0.03
    # a cross of reconstructions of different maps takes pairs of skies
    a, b = (hiphi.Reconstruction(e, "T", spec=cmb, Lmax=80) for e in (e0, e1))
    x = a.cross(b, noise_cross=0)
    pair = lambda s: tuple(tuple(None if f is None else f[i] for f in s) for i in range(2))
    sk = [pair(s) for s in sims[:17]]
    rx = maps.mc_rdn0(x, sk[0], [(sk[2 * i + 1], sk[2 * i + 2]) for i in range(8)], grid=grid)[0]
    assert abs(np.mean(rx[10:70] / x.N0()[10:70]) - 1) < 0.08
    with pytest.raises(ValueError, match="pair"):
        maps.mc_rdn0(x, sims[0], [(sims[1], sims[2])], grid=grid)
    # flat box
    n, box, edges = 48, np.radians(60.0), [10, 30, 60]
    fs = [flatsky.gaussian_teb(C, n, box, rng=rng) for _ in range(17)]
    assert isinstance(fs[0][0], tuple) and len(fs[0]) == 3
    out = flatsky.mc_rdn0_flat(r, fs[0], [(fs[2 * i + 1], fs[2 * i + 2]) for i in range(8)], box, edges)
    ref = flatsky.annular_average(r.N0(), n, box, edges)
    assert np.all(np.abs(np.asarray(out[1]) / ref - 1) < 0.15)
    fx = [pair(s) for s in fs]
    ox = flatsky.mc_rdn0_flat(x, fx[0], [(fx[2 * i + 1], fx[2 * i + 2]) for i in range(8)], box, edges)
    assert np.all(np.abs(np.asarray(ox[1]) / flatsky.annular_average(x.N0(), n, box, edges) - 1) < 0.25)


def test_split_power(cmb):
    """The power without noise bias against the explicit mean over four different splits, for one and two reconstructions, and
    its RDN0; noise that differs between the splits and from the model leaves no bias."""
    from itertools import permutations
    e = hiphi.Experiment(delta_T=3000.0, fwhm=20.0, lmin=2, lmax_T=40, lmax_P=40)
    r, b = (hiphi.Reconstruction(e, f, spec=cmb, Lmax=50) for f in ("T", "TEB"))
    rng, m = np.random.default_rng(8), 5
    lens, noise = r.Clen, r.Ctot - r.Clen

    def sky(amp=1.0):
        c = maps.gaussian_alm(lens, rng=rng)
        return [tuple(x + n for x, n in zip(c, maps.gaussian_alm(noise * m * amp * (1 + 0.5 * i), rng=rng)))
                for i in range(m)]
    d, s1, s2 = sky(), sky(), sky()

    def ref(a, b, X, Y):
        def est(rec, i, j):
            q = [rec.normalize(maps.qe_alm(rec, *u[i], fields2=v[j], Lmax=50)) for u, v in ((X, Y), (Y, X))]
            return (q[0] + q[1]) / 2
        xa, xb = ({(i, j): est(rec, i, j) for i in range(m) for j in range(m) if i != j} for rec in (a, b))
        sets = list(permutations(range(m), 4))
        return sum(maps.alm_power(xa[i, j], xb[k, l]) for i, j, k, l in sets) / len(sets)
    p = maps.split_power(r, d)
    want = ref(r, r, d, d)
    assert np.allclose(p[1:], want[1:], rtol=1e-9, atol=1e-12 * np.abs(want).max())
    x = r.cross(b)
    assert np.allclose(maps.split_power(x, d, cache=False)[1:], ref(r, b, d, d)[1:], atol=1e-10 * np.abs(want).max())
    rd = maps.mc_rdn0(r, d, [(s1, s2)], splits=True)[0]
    want = 2 * (ref(r, r, d, s1) + ref(r, r, d, s2)) - 2 * ref(r, r, s1, s2)
    assert np.allclose(rd[1:], want[1:], atol=1e-10 * np.abs(want).max())
    with pytest.raises(ValueError, match="at least 4 splits"):
        maps.split_power(r, d[:3])
    # the mean over skies with four times the noise of the model is the N0 of the sky alone
    L = np.arange(2, 51)
    grid = maps.GLGrid(2 * 40 + 50, 50, thin=True)
    P = np.array([maps.split_power(r, sky(4.0), grid=grid) for _ in range(60)])[:, L]
    n0 = r.cross(r, noise_cross=0).N0()[L]
    z = (P.mean(0) - n0) / (P.std(0, ddof=1) / np.sqrt(len(P)))
    assert abs(np.sum(z)) / np.sqrt(len(L)) < 4 and np.mean(z ** 2) < 2
    assert np.median(r.N0()[L] / n0) > 1.02
    # flat box
    n, box, edges = 32, np.radians(60.0), [5, 20, 40]
    fd = [flatsky.gaussian_teb(r.Ctot, n, box, rng=rng) for _ in range(4)]
    Lc, pf = flatsky.split_power_flat(r, fd, box, edges)
    q = {(i, j): flatsky.normalize_flat(r, flatsky.qe_flat(r, *fd[i], box, fields2=fd[j]), box)
         for i in range(4) for j in range(4) if i != j}
    want = np.mean([flatsky.annular_power(q[i, j], box, edges, b=q[k, l])[1] for i, j, k, l in permutations(range(4))], axis=0)
    assert np.allclose(pf, want, rtol=1e-9) and len(Lc) == 2
    fs = [[flatsky.gaussian_teb(r.Ctot, n, box, rng=rng) for _ in range(4)] for _ in range(2)]
    assert np.all(np.isfinite(flatsky.mc_rdn0_flat(r, fd, [fs], box, edges, splits=True)[1]))


def test_checks_and_self_cross(cmb):
    """A cross of a reconstruction with itself for two independent maps takes pairs of skies; impossible or misplaced
    noise_cross; formats of RDN0; estimators of one map with two cuts are one map in a cross."""
    e = hiphi.Experiment(delta_T=300.0, fwhm=20.0, lmin=2, lmax_T=40, lmax_P=40)
    r = hiphi.Reconstruction(e, "T", spec=cmb, Lmax=50)
    b = hiphi.Reconstruction(e, "TEB", spec=cmb, Lmax=50)
    x = r.cross(r, noise_cross=0)
    s = [maps.gaussian_alm(r.Ctot, rng=i) for i in range(6)]
    p = [(s[0], s[1]), (s[2], s[3]), (s[4], s[5])]
    est = lambda u, v: r.normalize(maps.qe_alm(r, *u, fields2=v, Lmax=50))
    C = lambda i, j: maps.alm_power(est(p[i][0], p[j][0]), est(p[i][1], p[j][1]))
    want = 2 * (C(0, 1) + C(0, 2)) - 2 * C(1, 2)
    assert np.allclose(maps.mc_rdn0(x, p[0], [p[1:]])[0][1:], want[1:], atol=1e-10 * np.abs(want).max())
    with pytest.raises(ValueError, match="pair"):
        maps.mc_rdn0(x, s[0], [(s[1], s[2])])
    n, box, edges = 32, np.radians(60.0), [5, 20, 40]
    f = [flatsky.gaussian_teb(r.Ctot, n, box, rng=i) for i in range(6)]
    q = [(f[0], f[1]), (f[2], f[3]), (f[4], f[5])]
    fest = lambda u, v: flatsky.normalize_flat(r, flatsky.qe_flat(r, *u, box, fields2=v), box)
    D = lambda i, j: flatsky.annular_power(fest(q[i][0], q[j][0]), box, edges, b=fest(q[i][1], q[j][1]))[1]
    assert np.allclose(flatsky.mc_rdn0_flat(x, q[0], [q[1:]], box, edges)[1], 2 * (D(0, 1) + D(0, 2)) - 2 * D(1, 2), rtol=1e-9)
    # one pair of maps: RDN0 takes plain spectra too
    assert np.allclose(x.RDN0({"TT": x.Ctot[0, 0, :, 0, 0]}), x.N0(), rtol=1e-12)
    assert np.allclose(x.RDN0(x.Ctot[0, 0]), x.N0(), rtol=1e-12)
    for bad in ((1.0, 1.0), (-1.0, -1.0)):
        with pytest.raises(ValueError, match="noise_cross is not possible"):
            r.cross(r, bad)
        with pytest.raises(ValueError, match="noise_cross is not possible"):
            hiphi.Reconstruction(e, "T", spec=cmb, Lmax=50, exp_grad=e, noise_cross=bad)
    with pytest.raises(ValueError, match="keys are pairs"):
        r.cross(b, {(0, 1): 0})
    cut = hiphi.Experiment(delta_T=300.0, fwhm=20.0, lmin=2, lmax_T=30, lmax_P=30)
    two = hiphi.Reconstruction(e, "T", spec=cmb, Lmax=50, exp_grad=cut)
    y = two.cross(b)
    assert two.one_map and not y.separate_maps
    assert np.all(np.isfinite(maps.mc_rdn0(y, s[0], [(s[1], s[2])])[0]))
    split = hiphi.Reconstruction(e, "T", spec=cmb, Lmax=50, exp_grad=e, noise_cross=0)
    with pytest.raises(ValueError, match="tuple of the 2 data maps"):
        maps.qe_alm(split, *s[0])
    with pytest.raises(ValueError, match="noise_cross is not possible"):      # b cannot have all the noise of both maps
        split.cross(b)
    with pytest.raises(TypeError, match="each side"):
        maps.mean_field(x, s)
    with pytest.raises(ValueError, match="single data map"):
        hiphi.IterativeLensing(e, "T", exp_grad=e)
    # sources do not respond to the CMB spectra
    src = hiphi.Reconstruction(e, "T", spec=cmb, Lmax=50, field="src")
    assert not np.any(hiphi.cmb_derivatives(src, [2, 20, 41], n1=False)[0]["TT"])
    d = [hiphi.cmb_derivatives(z, [2, 20, 41], "TT", n1=False)[0]["TT"] for z in (r, r.cross(src))]
    assert np.allclose(d[1], d[0] / 2, rtol=1e-12)


def test_review_cases(cmb):
    """RDN0 with cross-spectra that are not symmetric in the fields, and from only the spectra that enter; mean fields of
    split estimates; infinite noise; kernels that are not available."""
    e = hiphi.Experiment(delta_T=300.0, fwhm=20.0, lmin=2, lmax_T=40, lmax_P=40)
    rT, rE = (hiphi.Reconstruction(e, f, spec=cmb, Lmax=50) for f in ("T", "EB"))
    x = rE.cross(rT, noise_cross=0)
    C = np.array(rT.Clen)
    C[:, 0, 1] *= 2                                                      # <T_0 E_1>, which does not enter E x T
    C[:, 1, 0] *= 1.5
    want = x.RDN0(C[None, None])
    assert np.allclose(x.RDN0({"TE": C[:, 0, 1], "ET": C[:, 1, 0]}), want, rtol=1e-12)
    assert np.allclose(x.RDN0({"TE": C[:, 1, 0]}), want, rtol=1e-12)
    assert np.allclose(want[2:], 1.5 ** 2 * x.N0()[2:] - 0.5 ** 2 * x.N0()[2:], rtol=1e-9)
    with pytest.raises(ValueError, match="missing required spectra \\['TE'\\]"):
        x.RDN0({"TT": C[:, 0, 0]})
    cut = hiphi.Experiment(delta_T=300.0, fwhm=20.0, lmin=2, lmax_T=30, lmax_P=30)
    two = hiphi.Reconstruction(e, "T", spec=cmb, Lmax=50, exp_grad=cut)
    d = {k: {"TT": two.Ctot[k][:n, 0, 0]} for k, n in (((0, 0), 41), ((0, 1), 31), ((1, 1), 31))}
    assert np.allclose(two.RDN0(d), two.N0(), rtol=1e-12)
    with pytest.raises(NotImplementedError):
        rT.cross(rT, noise_cross=0).bispectrum()
    with pytest.raises(NotImplementedError, match="profile"):
        hiphi.Reconstruction(e, "T", spec=cmb, Lmax=50, field=hiphi.Profile(np.ones(41))).N2_M([10])
    N = e.noise(40)[0].copy()
    N[:6] = np.inf
    lost = hiphi.Experiment(delta_T=300.0, fwhm=20.0, N_T=N, N_P=2 * N, lmin=6, lmax_T=40, lmax_P=40)
    r = hiphi.Reconstruction(lost, "TEB", spec=cmb, Lmax=50, exp_grad=lost, noise_cross=0)
    assert np.all(r.Ctot[:, :, :6, 0] == 0) and maps.gaussian_alm(r.Ctot, rng=1)[0][0].shape
    for x in (np.nan, np.inf, -np.inf):
        with pytest.raises(ValueError, match="finite"):
            rT.cross(rT, (np.full(41, x), np.zeros(41)))
    with pytest.raises(ValueError, match="N_T must be >= 0"):
        hiphi.Experiment(delta_T=300.0, fwhm=20.0, N_T=np.full(41, -1e6), lmin=2, lmax_T=40, lmax_P=40)
    neg = hiphi.Experiment(delta_T=300.0, fwhm=20.0, N_T=np.ones(41), lmin=2, lmax_T=40, lmax_P=40)
    object.__setattr__(neg, "N_T", np.full(41, -1e6))
    with pytest.raises(ValueError, match="negative"):
        hiphi.Reconstruction(neg, "T", spec=cmb, Lmax=50, exp_grad=neg, noise_cross=0)
    for k in (0, 1):                                    # T (or E, B) not observed at one multipole: the other fields still are
        NN = [np.array(x) for x in e.noise(40)]
        NN[k][10] = np.inf
        gap = hiphi.Experiment(delta_T=300.0, fwhm=20.0, N_T=NN[0], N_P=NN[1], lmin=2, lmax_T=40, lmax_P=40)
        r = hiphi.Reconstruction(gap, "TEB", spec=cmb, Lmax=50)
        assert np.isclose(r.est.F[10, 1 - k, 1 - k] * r.Ctot[10, 1 - k, 1 - k], 1) and not np.any(r.est.F[10, k])
    rG = hiphi.Reconstruction(e, "TEB", spec=cmb, Lmax=50)
    d = {a + b: rG.Ctot[:, i, j] for i, a in enumerate("TEB") for j, b in enumerate("TEB")}
    assert np.allclose(rG.RDN0(d), rG.N0(), rtol=1e-12)
    with pytest.raises(ValueError, match="must be the same"):
        rG.RDN0({**d, "ET": 2 * d["ET"]})
    # mean fields: x(S, S) without the products of a split with itself
    sims = [[maps.gaussian_alm(rT.Ctot, rng=10 * i + j) for j in range(4)] for i in range(2)]
    mf = maps.mean_field(rT, sims, splits=True)
    ref = np.mean([rT.normalize(maps.qe_alm(rT, *sims[0][i], fields2=sims[0][j], Lmax=50))
                   for i in range(4) for j in range(4) if i != j], axis=0)
    assert np.allclose(mf[0], ref, atol=1e-10 * np.abs(ref).max())
    p, q = maps.split_power(rT, sims[1], mean_field=mf), maps.split_power(rT, sims[1])
    x1 = np.mean([rT.normalize(maps.qe_alm(rT, *sims[1][i], fields2=sims[1][j], Lmax=50))
                  for i in range(4) for j in range(4) if i != j], axis=0)
    want = q - maps.alm_power(x1, mf[0]) - maps.alm_power(x1, mf[1]) + maps.alm_power(mf[0], mf[1])
    assert np.allclose(p[1:], want[1:], atol=1e-10 * np.abs(want).max())
    low = hiphi.Reconstruction(e, "T", spec=cmb, Lmax=40)
    cut = [m[:41, 10:-10] for m in mf]
    assert np.allclose(maps.split_power(low.cross(rT), sims[1], mean_field=(cut[0], mf[1])),
                       maps.split_power(low.cross(rT), sims[1], mean_field=cut), rtol=1e-12)
    for bad in (mf[0], cut):
        with pytest.raises(ValueError, match="mean"):
            maps.split_power(rT, sims[1], mean_field=bad)
    n, box, edges = 32, np.radians(60.0), [5, 20, 40]
    fs = [[flatsky.gaussian_teb(rT.Ctot, n, box, rng=10 * i + j) for j in range(4)] for i in range(2)]
    mf = flatsky.mean_field_flat(rT, fs, box, splits=True)
    got = flatsky.split_power_flat(rT, fs[1], box, edges, mean_field=mf)[1]
    y = flatsky.mean_field_flat(rT, [fs[1], fs[1]], box, splits=True)[0]
    for bad in (mf[0], [m[:20] for m in mf]):
        with pytest.raises(ValueError, match="mean"):
            flatsky.split_power_flat(rT, fs[1], box, edges, mean_field=bad)
    P = lambda a, b: flatsky.annular_power(a, box, edges, b=b)[1]
    want = flatsky.split_power_flat(rT, fs[1], box, edges)[1] - P(y, mf[1]) - P(mf[0], y) + P(*mf)
    assert np.allclose(got, want, rtol=1e-9)


def test_asymmetric_cross_reuses_weights():
    from copy import deepcopy
    F = np.tile(np.eye(3), (11, 1, 1))
    F[:2] = 0
    a = hiphi.Leg(0, {0: np.ones(11)})
    b = hiphi.Leg(0, {2: -0.5 * np.ones(11), -2: -0.5 * np.ones(11)})
    x = hiphi.Estimator([hiphi.Term(t, t, np.ones(11)) for t in (a, b)], F)
    C = np.zeros_like(F)
    C[:, 0, 1] = 0.6
    auto, ref = (hiphi.FullSkyBiases(x, y, C, F).N0u() for y in (x, deepcopy(x)))
    assert np.allclose(auto, ref, rtol=1e-12, atol=1e-12)


def test_self_cross_blocks_and_cuts(cmb):
    e = hiphi.Experiment(6, 1.4, 2, 40, 40)
    g = hiphi.Experiment(6, 1.4, 2, 30, 30)
    r = hiphi.Reconstruction(e, "T", spec=cmb, exp_grad=g, noise_cross=0)
    data = {k: r.Ctot[k] for k in ((0, 0), (0, 1), (1, 1))}
    assert np.allclose(r.cross(r).RDN0(data), r.N0(), rtol=1e-10, atol=0)
    t = hiphi.Reconstruction(e, "T", spec=cmb)
    n = e.noise()[0].copy()
    with pytest.raises(ValueError, match="noise_cross is not possible"):
        t.cross(t, (-2 * n, 0.0))
    n[:10] = np.inf
    b = hiphi.Reconstruction(hiphi.Experiment(6, 1.4, 10, 40, 40, N_T=n), "T", spec=cmb)
    assert np.isfinite(t.cross(b).N0()[2])
    assert not np.any(t.hardened("src").N0()[-2:])
    assert hiphi.Reconstruction(e, pairs="EB", spec=cmb, exp_grad=e).N0()[-1] == 0


def test_noise_of_three_maps(cmb):
    """The noise of all the maps must be a covariance itself, also where the common CMB hides that it is not; only the multipoles that
    the filters use matter."""
    e = hiphi.Experiment(6, 1.4, 2, 40, 40)
    n = e.noise(40, "T")[0]
    one = hiphi.Reconstruction(e, "T", spec=cmb)

    def three(c):
        N = (c * np.where(np.isfinite(n), n, 0.0), 0.0)
        return hiphi.Reconstruction(e, "T", spec=cmb, exp_grad=e, noise_cross=N).cross(one, noise_cross=N)
    assert np.isfinite(three(-0.49).N0()[2])
    with pytest.raises(ValueError, match="noise_cross is not possible"):
        three(-0.6)
    m = n.copy()
    m[:10] = np.inf
    b = hiphi.Reconstruction(hiphi.Experiment(6, 1.4, 10, 40, 40, N_T=m), "T", spec=cmb)
    ref = b.cross(b, noise_cross=(0.5 * np.where(np.isfinite(m), m, 0.0), 0.0)).N0()
    assert np.allclose(b.cross(b, noise_cross=(0.5 * m, 0.0)).N0(), ref, rtol=1e-12)
    z = np.where(np.arange(41) < 10, 0.0, 1000.0)                                  # no noise given below lmin
    b = hiphi.Reconstruction(hiphi.Experiment(6, 1.4, 10, 40, 40, N_T=z), "T", spec=cmb)
    assert np.isfinite(b.cross(b, noise_cross=(500.0, 0.0)).N0()[2])
    with pytest.raises(ValueError, match="real"):
        one.cross(one, noise_cross=(0.5j * np.ones(41), 0.0))


def test_end_of_hardened_and_joint(cmb):
    e, g = hiphi.Experiment(6, 1.4, 2, 40, 40), hiphi.Experiment(10, 2.0, 2, 40, 40)
    with pytest.warns(UserWarning, match="null target"):
        n = [hiphi.Reconstruction(e, pairs="EE", spec=cmb).hardened("amp").N0()]
        n += [hiphi.Reconstruction(e, "T", spec=cmb, exp_grad=g, noise_cross=0, symmetrize=s).hardened("src").N0() for s in (False, True)]
    for x in n:
        assert np.all(x[2:79] > 0) and not np.any(x[79:])
    # legs with two different combinations of T and E: the curl responds at L = 2 lmax - 1
    C = hiphi.Reconstruction(e, "TEB", spec=cmb).Ctot[:13]
    D = C * np.array([[3.0, 1, 1], [1, 0.5, 1], [1, 1, 1]])
    F = np.array([hiphi.estimators.inverse_filter(x, 2, 10, 10) for x in (C, D)])
    x = hiphi.quadratic(12, C, F, field="curl", pairs="TT")
    assert abs(hiphi.FullSkyBiases(x, x, C, C).response()[19]) > 0


@pytest.mark.parametrize("field, against, pairs, lost", [
    ("curl", "rot", "EE", (77, 78)), ("rot", "curl", "BB", (77, 78)), ("lens", "amp", "TE", (80,)), ("lens", "rot", "EB", (80,)),
    ("amp", "curl", "EB", (80,)), ("curl", "rot", "EE,EB,BB", (1, 79, 80))])
def test_end_of_hardened(cmb, field, against, pairs, lost):
    """No spurious noise where the response is cancelled completely, as there are too few pairs of multipoles"""
    r = hiphi.Reconstruction(hiphi.Experiment(6, 1.4, 2, 40, 40), pairs=pairs, field=field, spec=cmb)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        n = r.hardened(against).N0()
    assert not np.any(n[list(lost)]) and np.all(n >= 0) and np.all(np.delete(n, lost)[2:-3] > 0)


def test_optimal_symmetrization(cmb, exps):
    """symmetrize="optimal": the smallest N0 at each L of the combinations of the two orders of the maps, with a consistent N0, N1 and
    estimator on maps, also after hardening and for maps with different noise."""
    e0, e1, e2 = exps
    L = np.arange(5, 780)
    for fields, g, gain, kw in (("T", e1, 0.95, {}), ("TEB", e1, 0.95, {}), ("T", e2, 1.0, dict(noise_cross=0)),
                                ("T", e1, 0.95, dict(weights="squeezed-dilation")), ("TEB", e1, 0.98, dict(curl=True))):
        kw = dict(spec=cmb, Lmax=800, exp_grad=g, symmetrize="optimal", **kw)
        best = hiphi.Reconstruction(e0, fields, **kw)
        one, mean = (hiphi.Reconstruction(e0, fields, **{**kw, "symmetrize": s}) for s in (False, True))
        for harden in (False, True) if fields == "T" else (False,):
            x = [r.hardened("src") if harden else r for r in (one, mean, best)]
            n1, nm, nb = (r.N0()[L] for r in x)
            assert np.all(nb <= np.minimum(n1, nm) * (1 + 1e-6)) and np.min(nb / nm) < gain, (fields, harden)
        if fields == "T":
            assert np.abs(x[2].response("src")[L]).max() < 1e-8 * np.abs(best.response("src")[L]).max()
            assert x[2].symmetrize == "optimal"
        # no other weights are better
        for d in (-0.02, 0.02):
            y = hiphi.Reconstruction(e0, fields, **kw)
            y.est = y._weight_orders(y._order_weights(*(y._order(i).est for i in (0, 1))) * np.array([[1 + d], [1]]))
            assert np.all(y.N0()[L] >= best.N0()[L] * (1 - 1e-9))
    # the same estimator as one of one data map: N1 and the maps
    kw = dict(spec=cmb, Lmax=800, exp_grad=e1)
    r = hiphi.Reconstruction(e0, "T", symmetrize="optimal", **kw)
    s = hiphi.Reconstruction(e0, spec=cmb, Lmax=800, est=_absorbed(r.est))
    assert np.allclose(r.N0()[1:], s.N0()[1:], rtol=1e-10, atol=0)
    c = dict(beta_max=np.radians(5), rk=np.radians(4))
    assert np.allclose(r.N1(flat=True, **c), s.N1(flat=True, **c), rtol=1e-8, atol=0)
    sky = maps.gaussian_alm(s.Ctot, rng=1)
    a = maps.qe_alm(s, *sky)
    assert np.allclose(maps.qe_alm(r, *sky), a, rtol=0, atol=1e-10 * np.abs(a).max())
    # equal maps: the usual estimator
    u, v = hiphi.Reconstruction(e0, "T", spec=cmb, Lmax=800), hiphi.Reconstruction(e0, "T", spec=cmb, Lmax=800, exp_grad=e0, symmetrize="optimal")
    assert np.allclose(u.N0(), v.N0(), rtol=1e-9)
    with pytest.raises(ValueError, match="symmetrize must be"):
        hiphi.Reconstruction(e0, "T", symmetrize="best", **kw)


def test_varying_depth(cmb):
    """N0 and RDN0 for a varying depth against the average of those of the local noise levels, with the same filter; the moments of
    the depth on a map; and simulations of a noise that varies over the sky."""
    e = hiphi.Experiment(delta_T=1500.0, fwhm=20.0, lmin=2, lmax_T=40, lmax_P=40)
    r, b = (hiphi.Reconstruction(e, f, spec=cmb, Lmax=50) for f in ("TEB", "T"))
    S, N = r.Clen, r.Ctot - r.Clen
    f, v = np.array([0.3, 0.5, 0.2]), np.array([0.5, 0.9, 2.1])
    depth = f @ v, f @ v ** 2
    for x in (r, r.cross(b)):
        assert np.allclose(x.N0(depth=(1, 1)), x.N0(), rtol=1e-12)
        assert np.allclose(x.RDN0(S + 1.3 * N, depth=(1, 1)), x.RDN0(S + 1.3 * N), rtol=1e-12)
        want = sum(p * x.RDN0(S + q * N, cl_model=S + q * N) for p, q in zip(f, v))
        assert np.allclose(x.N0(depth=depth), want, rtol=1e-11)
        want = sum(p * x.RDN0(S + 1.3 * q * N, cl_model=S + q * N) for p, q in zip(f, v))
        assert np.allclose(x.RDN0(S + 1.3 * N, depth=depth), want, rtol=1e-11)
    sky = r.cross(r, noise_cross=0)                                   # (nothing varies)
    assert np.allclose(sky.RDN0(1.2 * S, depth=depth), sky.RDN0(1.2 * S), rtol=1e-12)
    assert np.allclose(sky.N0(depth=depth), sky.N0(), rtol=1e-10)
    two = hiphi.Reconstruction(e, "TEB", spec=cmb, Lmax=50, exp_grad=e, noise_cross=0)       # two data maps of independent noise
    S2 = two.Ctot - np.eye(2)[:, :, None, None, None] * N
    want = sum(p * two.RDN0(S2 + q * (two.Ctot - S2), cl_model=S2 + q * (two.Ctot - S2)) for p, q in zip(f, v))
    assert np.allclose(two.N0(depth=depth), want, rtol=1e-10)
    for bad in ((1.0,), (1.0, 0.5), (np.nan, 1.0), 1.2):
        with pytest.raises(ValueError, match="depth must be"):
            r.N0(depth=bad)
    # a mask that is flat over three regions of these noise levels: <v> = 1 with the weights mask^2
    var, mask = np.repeat(v, (30, 50, 20)), np.ones(100)
    m = f @ v, f @ v ** 2
    assert np.allclose(maps.depth_moments(7 * var, mask), (1, m[1] / m[0] ** 2), rtol=1e-12)
    w = np.repeat([2.0, 1.0], 50)
    assert np.allclose(maps.depth_moments(var, mask, w), maps.depth_moments(np.append(var, var[:50]), np.ones(150)), rtol=1e-12)
    mask[:30] = 0.5
    var[mask == 1] = np.where(var[mask == 1] == 0.9, 1.0, 3.0)
    a = np.array([30 / 4, 50, 20]) @ [0.5, 1, 3] / (30 / 4 + 70)
    b4 = np.array([30 / 16, 50, 20]) / (30 / 16 + 70)
    assert np.allclose(maps.depth_moments(var, mask), (b4 @ [0.5, 1, 3] / a, b4 @ [0.25, 1, 9] / a ** 2), rtol=1e-12)
    for bad in ((var[:-1], mask), (-var, mask), (0 * var, mask), (var, 0 * mask)):
        with pytest.raises(ValueError, match="var"):
            maps.depth_moments(*bad)


def test_varying_depth_simulations(cmb):
    """The power of the estimates of a sky with noise of a depth that varies over it is N0(depth=...), and not N0."""
    e = hiphi.Experiment(delta_T=4000.0, fwhm=20.0, lmin=30, lmax_T=300, lmax_P=300)
    r = hiphi.Reconstruction(e, "T", spec=cmb, Lmax=300)
    grid = maps.GLGrid(900, 300, thin=True)
    x = np.repeat(np.cos(grid.geom["theta"]), grid.geom["nphi"].astype(int))
    v = 1 + 0.9 * x                                                  # <v> = 1, <v^2> = 1.27
    depth = maps.depth_moments(v, np.ones_like(v), grid.wpix)
    assert np.allclose(depth, (1, 1.27), rtol=1e-6)
    rng = np.random.default_rng(3)
    beam = np.sqrt((r.Ctot - r.Clen)[:, 0, 0])
    ns = 24
    P = 0
    for _ in range(ns):
        t = maps.gaussian_alm(r.Clen, rng=rng)[0]
        n = maps.ring_adjoint((np.sqrt(v * grid.wpix) * rng.standard_normal(v.shape))[None], 0, 300, grid.geom)[0]   # variance v / wpix
        P = P + maps.alm_power(r.normalize(maps.qe_alm(r, t + n * beam[maps.packed_index(300)[0]], None, None))) / ns
    L, k = np.arange(301), slice(100, 301)
    w = (2 * L + 1)[k] / r.N0()[k] ** 2
    n0, nd = r.N0()[k], r.N0(depth=depth)[k]
    amp = lambda n: np.sum(w * P[k] * n) / np.sum(w * n ** 2)
    err = np.sqrt(2 / ns / np.sum((2 * L + 1)[k]))
    assert abs(amp(nd) - 1) < 4 * err and amp(n0) - 1 > 10 * err, (amp(nd), amp(n0), err)


def test_split_power_list(cmb):
    """split_power of several reconstructions together, and the mean of the estimates of different splits."""
    e = hiphi.Experiment(delta_T=1500.0, fwhm=20.0, lmin=2, lmax_T=40, lmax_P=40)
    rs = [hiphi.Reconstruction(e, "TEB", spec=cmb, Lmax=50, curl=c) for c in (False, True)]
    sims = [[maps.gaussian_alm(rs[0].Ctot, rng=10 * i + j) for j in range(5)] for i in range(2)]
    d = sims[1]
    want = [maps.split_power(r, d) for r in rs]
    same = lambda a, b: np.allclose(a, b, rtol=0, atol=1e-10 * np.abs(b).max())
    P, x = maps.split_power(rs, d, return_estimate=True)
    assert all(same(p, q) for p, q in zip(P, want)) and all(same(p, q) for p, q in zip(maps.split_power(rs, d, cache=False), want))
    for r, q in zip(rs, x):
        assert same(q, np.mean([r.normalize(maps.qe_alm(r, *d[i], fields2=d[j], Lmax=50)) for i in range(5) for j in range(5)
                                if i != j], axis=0))
    mfs = [maps.mean_field(r, sims, splits=True) for r in rs]
    P2, x2 = maps.split_power(rs, d, mean_field=mfs, return_estimate=True)
    assert all(same(p, maps.split_power(r, d, mean_field=m)) for p, r, m in zip(P2, rs, mfs)) and all(map(same, x2, x))
    high = maps.mean_field(hiphi.Reconstruction(e, "TEB", spec=cmb, Lmax=60), sims, splits=True)
    assert same(maps.split_power(rs[0], d, mean_field=high, return_estimate=True)[0], maps.split_power(rs[0], d, mean_field=high))
    p, q = maps.split_power(rs[0], d, mean_field=mfs[0], return_estimate=True)
    assert same(p, P2[0]) and same(q, x[0])
    with pytest.raises(ValueError, match="same Lmax"):
        maps.split_power([rs[0], hiphi.Reconstruction(e, "TEB", spec=cmb, Lmax=40)], d)
    with pytest.raises(ValueError, match="one pair"):
        maps.split_power(rs, d, mean_field=mfs[0][:1])
    with pytest.raises(TypeError, match="Reconstructions"):
        maps.split_power(rs[0].cross(rs[1]), d, return_estimate=True)
