"""Map-level flat-sky estimators (flatsky.maps.qe_flat) against a direct convolution sum over input modes,
xbar(L) = sum_terms h(|L|) i^S exp(-i S phi_L) box^-2 sum_l1 a(l1) b(L - l1), for several estimators, plus the shared
list call.  The statistical normalization (<xbar conj(xbar)> = box^2 N0u, <xbar phi*> = box^2 R C^phiphi) was checked
with Gaussian and first-order lensed simulations (1-3 per cent per band, consistent with the simulation noise)."""

import numpy as np
import pytest

from hiphi import estimators as es
from hiphi.flatsky.maps import _interp, lgrid, qe_flat, spin_components


def _direct(est, T, E, B, box, Ls, shift=0.5):
    n = T.shape[0]
    k = np.fft.fftfreq(n, 1.0 / n).astype(int)
    ok = np.abs(k) < n // 2                       # Nyquist row/column dropped, as in qe_flat
    lx, ly = lgrid(n, box)
    ll = np.hypot(lx, ly)
    e = np.where(ll > 0, (lx + 1j * ly) / np.where(ll > 0, ll, 1.0), 1.0)
    X = spin_components(T, E, B)
    pos = {kk: i for i, kk in enumerate(k)}

    def leg(tm_leg):
        a = sum(_interp(w, ll - shift) * X[b] for b, w in est.cW(tm_leg).items())
        a = a * 1j ** (-tm_leg.s) * e ** tm_leg.s
        return np.where(ok[:, None] & ok[None, :], a, 0)

    out = []
    for (Kx, Ky) in Ls:
        dk = 2 * np.pi / box
        L = dk * np.hypot(Kx, Ky)
        eL = (Kx + 1j * Ky) / np.hypot(Kx, Ky)
        tot = 0
        for tm in est.terms:
            A, Bm = leg(tm.A), leg(tm.B)
            s = 0
            for i, kx in enumerate(k):
                for j, ky in enumerate(k):
                    px, py = Kx - kx, Ky - ky
                    if px in pos and py in pos:
                        s += A[i, j] * Bm[pos[px], pos[py]]
            h = np.interp(L - shift, np.arange(len(tm.h)), tm.h)
            tot += h * 1j ** tm.S * np.conj(eL) ** tm.S * s / box ** 2
        out.append(tot)
    return np.array(out)


@pytest.mark.parametrize("field,fields", [("lens", "T"), ("curl", "EB"), ("lens", "TEB"), ("amp", "TEB"),
                                          ("rot", "EB"), ("src", "T")])
def test_qe_flat_direct(field, fields, n=24, lmax=40):
    rng = np.random.default_rng(4)
    box = 2 * np.pi * n / (2.2 * lmax)           # modes to 1.1 lmax in each direction
    l = np.arange(lmax + 1.0)
    TT, EE, BB = 1e3 / (l + 10) ** 1.5, 30 / (l + 20) ** 1.2, 3 / (l + 20)
    TE = 0.5 * np.sqrt(TT * EE) * np.cos(l / 15)
    Cw = es.teb_matrix(lmax, TT=TT, EE=EE, BB=BB, TE=TE)
    F = np.linalg.inv(Cw[2:] + 0.1 * np.eye(3) * TT[2:, None, None])
    F = np.concatenate([np.zeros((2, 3, 3)), F])
    est = es.quadratic(lmax, Cw, F, field=field, fields=fields)
    T, E, B = (rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)) for _ in range(3))
    x = qe_flat(est, T, E, B, box)
    k = np.fft.fftfreq(n, 1.0 / n).astype(int)
    Ls = [(1, 0), (3, -2), (0, 7), (-9, 5), (11, 11)]
    d = _direct(est, T, E, B, box, Ls)
    got = np.array([x[np.flatnonzero(k == a)[0], np.flatnonzero(k == b)[0]] for a, b in Ls])
    assert np.allclose(got, d, rtol=1e-10, atol=1e-12 * np.abs(d).max())


def test_qe_flat_list(n=32, lmax=50):
    rng = np.random.default_rng(5)
    box = 2 * np.pi * n / (2.2 * lmax)
    l = np.arange(lmax + 1.0)
    Cw = es.teb_matrix(lmax, TT=1e3 / (l + 10) ** 1.5, EE=30 / (l + 20) ** 1.2)
    F = np.broadcast_to(np.diag([1.0, 1.0, 1.0]), (lmax + 1, 3, 3)).copy()
    ests = [es.quadratic(lmax, Cw, F, field=f, fields="TEB") for f in ("lens", "curl")]
    T, E, B = (rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)) for _ in range(3))
    joint = qe_flat(ests, T, E, B, box)
    for e_, j in zip(ests, joint):
        assert np.allclose(qe_flat(e_, T, E, B, box), j, rtol=0, atol=1e-13 * np.abs(j).max())
    assert qe_flat([], T, E, B, box) == []
    # estimator with shorter h than Lmax must be zero beyond len(h) - 1, not extrapolated
    est_short = es.quadratic(lmax, Cw, F, "lens", "T", Lmax=20)
    xs = qe_flat(est_short, T, E, B, box, Lmax=2 * lmax)
    lx, ly = lgrid(n, box)
    assert np.all(xs[np.hypot(lx, ly) >= 21.0] == 0)


def test_flatgrid_conjugate_and_gaussian_teb(n=32, lmax=50):
    """FlatGrid reuse and Hermitian conjugate-leg/product shortcuts match the direct sum and no-grid call to
    rounding; gaussian_teb with ducc0 r2c matches np.fft.fft2 with the same RNG seed."""
    from hiphi.flatsky.maps import FlatGrid, gaussian_teb
    box = 2 * np.pi * n / (2.2 * lmax)
    l = np.arange(lmax + 1.0)
    TT, EE, BB = 1e3 / (l + 10) ** 1.5, 30 / (l + 20) ** 1.2, 3 / (l + 20)
    TE = 0.5 * np.sqrt(TT * EE) * np.cos(l / 15)
    Cw = es.teb_matrix(lmax, TT=TT, EE=EE, BB=BB, TE=TE)
    Ctot = Cw + 0.1 * np.eye(3) * TT[:, None, None]
    F = es.inverse_filter(Ctot, 2, lmax, lmax, joint=True)
    # Check gaussian_teb against np.fft.fft2 reference (even and odd n)
    for nt in (n, n + 1):
        bt = 2 * np.pi * nt / (2.2 * lmax)
        T, E, B = gaussian_teb(Ctot, nt, bt, rng=17)
        rng = np.random.default_rng(17)
        lx, ly = lgrid(nt, bt)
        t = np.hypot(lx, ly) - 0.5
        M = np.empty((nt, nt, 3, 3))
        for i in range(3):
            for j in range(i, 3):
                M[..., i, j] = M[..., j, i] = _interp(Ctot[:, i, j], t, band=False) * (t < len(Ctot) - 0.5)
        w, v = np.linalg.eigh(M)
        S = np.einsum("...ik,...k,...jk->...ij", v, np.sqrt(np.clip(w, 0, None)), v)
        W = np.stack([np.fft.fft2(rng.normal(size=(nt, nt))) for _ in range(3)], axis=-1) * (bt / nt)
        X = np.einsum("...ij,...j->...i", S, W)
        for a, b in zip((T, E, B), (X[..., 0], X[..., 1], X[..., 2])):
            assert np.allclose(a, b, rtol=0, atol=1e-13 * np.abs(b).max())

    # Check Hermitian skies with FlatGrid + conjugate legs/products against _direct
    sky1 = gaussian_teb(Ctot, n, box, rng=1)
    sky2 = gaussian_teb(Ctot, n, box, rng=2)
    fg = FlatGrid(n, box, lmax, Lmax=2 * lmax)
    k = np.fft.fftfreq(n, 1.0 / n).astype(int)
    Ls = [(1, 0), (3, -2), (0, 7), (-9, 5)]
    for field, fields in (("lens", "TEB"), ("curl", "TEB"), ("tau", "TEB"), ("rot", "EB"), ("src", "T")):
        est = es.quadratic(lmax, Cw, F, field=field, fields=fields)
        xg = qe_flat(est, *sky1, box, grid=fg)
        xn = qe_flat(est, *sky1, box)
        assert np.allclose(xg, xn, rtol=0, atol=1e-14 * np.abs(xn).max())
        d = _direct(est, *sky1, box, Ls)
        got = np.array([xg[np.flatnonzero(k == a)[0], np.flatnonzero(k == b)[0]] for a, b in Ls])
        assert np.allclose(got, d, rtol=1e-11, atol=1e-12 * np.abs(d).max())
    # fields2 + list call with FlatGrid
    ests = [es.quadratic(lmax, Cw, F, field=f, fields="TEB") for f in ("lens", "curl")]
    j1 = qe_flat(ests, *sky1, box, fields2=sky2, grid=fg)
    j2 = qe_flat(ests, *sky1, box, fields2=sky2)
    for a, b in zip(j1, j2):
        assert np.allclose(a, b, rtol=0, atol=1e-14 * np.abs(b).max())
    with pytest.raises(ValueError, match="grid"):
        qe_flat(ests[0], *sky1, box * 1.1, grid=fg)


def test_flat_no_reference_cycles():
    """FlatSkyBiases.N0u and response leave no reference cycles, which would keep their large work arrays alive
    until a garbage-collection pass (a recursive closure once grew the memory by ~200 MB per multipole)."""
    import gc

    import hiphi
    lmax = 200
    l = np.arange(lmax + 1.0)
    Cw = es.teb_matrix(lmax, TT=1e3 / (l + 10) ** 1.5, EE=30 / (l + 20) ** 1.2, BB=1 / (l + 20))
    F = np.broadcast_to(np.eye(3), (lmax + 1, 3, 3)).copy()
    est = es.quadratic(lmax, Cw, F, fields="TEB")
    fb = hiphi.FlatSkyBiases(est, est, Cw, Cw, Clen=Cw)
    fb.N0u([50])
    gc.collect()
    gc.disable()
    try:
        fb.N0u([50])
        fb.response([50])
        fb.response([50], field="amp")
        assert gc.collect() == 0
    finally:
        gc.enable()


def test_mc_rdn0_flat(cmb):
    """Flat-sky Monte Carlo RDN0 (mc_rdn0_flat, normalize_flat) agrees with the semi-analytic RDN0 of the measured
    spectra for data with 1.3 times the model spectra (RDN0 = 1.6 N0), for an auto- and a cross-spectrum, within the
    simulation noise; the normalized quadratic estimate of a model simulation has the band powers of N0."""
    import hiphi
    from hiphi.flatsky import annular_average, annular_power, gaussian_teb, mc_rdn0_flat, normalize_flat
    exp = hiphi.Experiment(delta_T=40.0, fwhm=5.0, lmin=2, lmax_T=120, lmax_P=120)
    rT = hiphi.Reconstruction(exp, "T", spec=cmb, Lmax=100)
    rP = hiphi.Reconstruction(exp, "EB", spec=cmb, Lmax=100)
    n, box = 288, 2 * np.pi
    d = gaussian_teb(1.3 * rT.Ctot, n, box, rng=5)
    cl = {}
    for k, (i, j) in {"TT": (0, 0), "EE": (1, 1), "BB": (2, 2), "TE": (0, 1)}.items():
        c = annular_power(d[i], box, np.arange(122) - 0.5, b=d[j])[1]         # one band per multipole
        cl[k] = np.where(np.isfinite(c), c, 0.0)
    sims = [(gaussian_teb(rT.Ctot, n, box, rng=100 + 2 * i), gaussian_teb(rT.Ctot, n, box, rng=101 + 2 * i))
            for i in range(8)]
    edges = np.array([2, 40, 100])
    x = rT.cross(rP)
    for r in (rT, rP, x):
        Lc, m, e = mc_rdn0_flat(r, d, sims, box, edges)
        an = annular_average(r.RDN0(cl), n, box, edges)
        assert np.all(edges[:-1] < Lc) and np.all(Lc < edges[1:])
        assert np.all(np.abs(m - an) < 4 * e)
        if r is not x:
            assert np.all(e < 0.03 * an) and np.all(an > 1.4 * annular_average(r.N0(), n, box, edges))
    # keeping the leg maps over the three products of a pair (the default) changes nothing
    rG = hiphi.Reconstruction(exp, "TEB", spec=cmb, Lmax=100)
    for r in (rT, x, rP.cross(hiphi.Reconstruction(exp, "EB", curl=True, spec=cmb, Lmax=100)), rG):
        _, m1, e1 = mc_rdn0_flat(r, d, sims[:2], box, edges)
        _, m0, e0 = mc_rdn0_flat(r, d, sims[:2], box, edges, cache=False)
        assert np.allclose(m1, m0, rtol=1e-10, atol=1e-13 * np.abs(m0).max())
        assert np.allclose(e1, e0, rtol=1e-8, atol=1e-13 * np.abs(e0).max())
    # kappa-normalized estimate of model simulations: band powers N0 (phi signal is absent)
    p = np.mean([annular_power(normalize_flat(rT, qe_flat(rT, *s, box), box, "kappa"), box, edges)[1]
                 for pair in sims for s in pair], 0)
    assert np.allclose(p, annular_average(rT.N0(), n, box, edges), rtol=0.03)
    with pytest.raises(ValueError, match="pairs"):
        mc_rdn0_flat(rT, d, [sims[0][0]], box, edges)
    with pytest.raises(ValueError, match="at least one"):
        mc_rdn0_flat(rT, d, [], box, edges)


def test_qe_flat_conjugate_groups(cmb):
    """qe_flat takes the conjugate halves of an estimator from their partners (Hermitian skies) with the result of
    the full evaluation, for one and two skies, even and odd grids, and leaves non-Hermitian skies to the full one."""
    import hiphi
    from hiphi import maps
    from hiphi.flatsky import gaussian_teb
    exp = hiphi.Experiment(delta_T=6.0, fwhm=1.4, lmin=30, lmax_T=120, lmax_P=100)
    R = hiphi.Reconstruction
    recs = [R(exp, "T", spec=cmb, Lmax=140), R(exp, "EB", spec=cmb, Lmax=140), R(exp, "TEB", spec=cmb, Lmax=140),
            R(exp, "TEB", curl=True, spec=cmb, Lmax=140), R(exp, "TEB", field="tau", spec=cmb, Lmax=140),
            R(exp, field="rot", pairs="EB", spec=cmb, Lmax=140), R(exp, "T", spec=cmb, Lmax=140).hardened("src")]

    def both(*a, **k):
        out = []
        for flag in (False, True):
            maps._STRUCTURAL_CONJ = flag
            try:
                out.append(qe_flat(*a, **k))
            finally:
                maps._STRUCTURAL_CONJ = True
        return out

    for n in (96, 97):
        box = 2 * np.pi * n / 300.0
        d, d2 = gaussian_teb(recs[2].Ctot, n, box, rng=5), gaussian_teb(recs[2].Ctot, n, box, rng=6)
        rng = np.random.default_rng(1)
        dn = tuple(a + 0.3 * np.abs(a).mean() * (rng.standard_normal(a.shape) + 1j * rng.standard_normal(a.shape))
                   for a in d)                                              # not the transform of real maps
        for r in recs:
            for X, Y in ((d, None), (d, d2), (dn, None), (d, dn)):
                x0, x1 = both(r, *X, box, fields2=Y)
                assert np.max(np.abs(x0)) > 0 and np.allclose(x1, x0, rtol=1e-12, atol=1e-13 * np.max(np.abs(x0)))
        x0, x1 = both([recs[2], recs[3]], *d, box, fields2=d2)
        assert all(np.allclose(b, a, rtol=1e-12, atol=1e-13 * np.max(np.abs(a))) for a, b in zip(x0, x1))


@pytest.mark.medium
def test_mc_n1_flat(cmb):
    """Monte Carlo N1 (mc_n1_flat) of deep polarization, where N1 is 10-20% of N0, agrees with the analytic N1
    within the simulation noise and detects it; lenses to 2 lmax, the modes that source N1."""
    import hiphi
    from hiphi.flatsky import annular_average, mc_n1_flat
    from hiphi.iterative import MAPLensing
    lmax, n, box = 500, 128, np.radians(12.0)
    exp = hiphi.Experiment(delta_T=0.3, fwhm=1.4, lmin=30, lmax_T=lmax, lmax_P=lmax)
    rec = hiphi.Reconstruction(exp, "EB", spec=cmb, Lmax=lmax)
    mp = MAPLensing(exp, "EB", sky="flat", n=n, box=box, spec=cmb, Lmax=2 * lmax, lmax_unl=lmax + 300)
    same, diff = [], []
    for q in range(6):
        phis = [mp.simulate(rng=100 * q + a)[1] for a in (1, 2)]
        # X[a][k]: lens a, unlensed CMB and noise k
        X = [[mp.simulate(rng=100 * q + 10 + k, phi=phis[a])[0] for k in (0, 1)] for a in (0, 1)]
        same += [(X[0][0], X[0][1]), (X[1][0], X[1][1])]
        diff += [(X[0][0], X[1][1]), (X[1][0], X[0][1])]
    edges = np.array([30, 170, 340, 500])
    Lc, m, e = mc_n1_flat(rec, same, diff, box, edges, group=2)
    an = annular_average(rec.N1(), n, box, edges)
    assert np.all(edges[:-1] < Lc) and np.all(Lc < edges[1:])
    assert np.all(np.abs(m - an) < 4 * e) and np.all(an[1:] > 4 * e[1:])
    assert np.all(an > 0.08 * annular_average(rec.N0(), n, box, edges))
    # the same mean without grouping or the leg-map cache; one estimate has no error
    _, m1, e1 = mc_n1_flat(rec, same, diff, box, edges)
    _, m0, e0 = mc_n1_flat(rec, same, diff, box, edges, group=2, cache=False)
    assert np.allclose(m1, m, rtol=1e-9) and np.allclose(m0, m, rtol=1e-10) and np.allclose(e0, e, rtol=1e-8)
    assert np.all(np.isnan(mc_n1_flat(rec, same[:2], diff[:2], box, edges, group=2)[2]))
    with pytest.raises(ValueError, match="same number"):
        mc_n1_flat(rec, same, diff[:-1], box, edges)
    with pytest.raises(ValueError, match="pairs"):
        mc_n1_flat(rec, [same[0][0]], [diff[0][0]], box, edges)
    with pytest.raises(ValueError, match="at least one"):
        mc_n1_flat(rec, [], [], box, edges)
    with pytest.raises(ValueError, match="group"):
        mc_n1_flat(rec, same, diff, box, edges, group=0)


def test_flat_response_lattice(cmb):
    """flatsky.flat_response: the flat-sky response at the lattice modes against a direct sum over the modes of a
    coarse lattice (temperature; the lowest modes, also at non-integer |L| - 1/2, where the steep low-L response
    must not be interpolated linearly), against the response at every multipole up to 2 lmax for lensing and curl,
    the L = 0 mode of a modulation estimator for shift = 0, and response="flat" in normalize_flat."""
    import hiphi
    from hiphi.flatsky import flat_response, normalize_flat
    from hiphi.flatsky.biases import FlatSkyBiases
    exp = hiphi.Experiment(delta_T=10.0, fwhm=3.0, lmin=2, lmax_T=120, lmax_P=120)
    a = hiphi.Reconstruction(exp, "T", spec=cmb, Lmax=100)

    def lattice(dk, kx, ky, a=a):
        box = 2 * np.pi / dk
        n = 2 * int(130 / dk) + 3
        x, y = lgrid(n, box)
        Lx, Ly = x[kx, ky], y[kx, ky]
        t = np.hypot(Lx, Ly) - 0.5
        X, Y = Lx - x, Ly - y
        t1, t2 = np.hypot(x, y) - 0.5, np.hypot(X, Y) - 0.5
        aL, a1, a2 = np.arctan2(Ly, Lx), np.arctan2(y, x), np.arctan2(Y, X)
        G = 0
        for tm in a.est.terms:
            h = _interp(np.asarray(tm.h), np.array([t]), band=False)[0]
            G = G + (h * _interp(a.est.cW(tm.A)[0], t1) * _interp(a.est.cW(tm.B)[0], t2)
                     * np.exp(1j * (tm.A.s * a1 + tm.B.s * a2 - tm.S * aL)))
        f = ((Lx * x + Ly * y) * _interp(a.Cresp[:, 0, 0], t1, False)
             + (Lx * X + Ly * Y) * _interp(a.Cresp[:, 0, 0], t2, False))
        R = flat_response()(a, n, box, 0.5)
        assert R.shape == (n, n)
        return np.sum(np.real(G * f)) / box ** 2, R[kx, ky], _interp(np.real(a.response()), np.array([t]), band=False)[0]

    # |L| = 1.5 (integer t), 2 (t = 3/2), 2 sqrt 2, 4 and 1 (t = 1/2, where h vanishes linearly towards t = 0)
    for (dk, kx, ky), tol in (((1.5, 1, 0), 5e-3), ((2.0, 1, 0), 5e-3), ((2.0, 1, 1), 5e-3), ((2.0, 2, 0), 5e-3),
                              ((1.0, 1, 0), 2e-2)):
        R_lat, R_fl, R_sph = lattice(dk, kx, ky)
        assert abs(R_fl / R_lat - 1) < tol                    # (a few 1e-3 from the discreteness of the lattice)
        assert abs(R_sph / R_lat - 1) > 3 * tol               # the spherical default is far off at these modes
    # a bias-hardened estimator (terms with different h, interpolated separately)
    ah = a.hardened("src")
    for dk, kx, ky in ((2.0, 1, 0), (2.0, 2, 0)):
        R_lat, R_fl, R_sph = lattice(dk, kx, ky, a=ah)
        assert abs(R_fl / R_lat - 1) < 5e-3
    # lensing and curl towards 2 lmax on a lattice of spacing 1 (the interpolant against the direct response)
    exp1 = hiphi.Experiment(delta_T=6.0, fwhm=1.4, lmin=30, lmax_T=150, lmax_P=150)
    for fields, curl in (("T", False), ("EB", True)):
        r = hiphi.Reconstruction(exp1, fields, curl=curl, spec=cmb, Lmax=300)
        fb = FlatSkyBiases(r.est, r.est, r.Ctot, r.Cresp, shift=0.5, Lmax=300)
        n2, box2 = 605, 2 * np.pi
        tab = flat_response(dense=20)(r, n2, box2, 0.5)
        lx, ly = lgrid(n2, box2)
        # (to 2 lmax - 40: nearer the integration on the grid of spacing dl = 2 alternates by 1-3% between even and
        # odd L)
        on = (np.abs(ly) < 1e-9) & (lx > 25.5) & (lx < 260.5)
        Lax = np.rint(lx[on]).astype(int)
        Ld = np.arange(20, 300)
        Rd = np.real(fb.response(Ld, field=r.field, dl=2.0))
        ref = np.interp(Lax - 0.5, Ld, Rd)                    # (linear between integers is accurate here)
        assert np.max(np.abs(np.real(tab[on]) / ref - 1)) < 5e-3, (fields, curl)
    # shift = 0 keeps the mode L = 0, which a modulation estimator responds to: its response is R(0)
    am = hiphi.Reconstruction(exp, "T", field="amp", spec=cmb, Lmax=100)
    fb0 = FlatSkyBiases(am.est, am.est, am.Ctot, am.Cresp, shift=0.0, Clen=am.Clen, Lmax=100)
    R0 = np.real(fb0.response([0], field="amp", dl=2.0))[0]
    box3 = 2 * np.pi / 18.0
    R = flat_response()(am, 15, box3, 0.0)
    assert abs(np.real(R[0, 0]) / R0 - 1) < 1e-10
    # response="flat" in normalize_flat divides by the same response
    xbar = np.ones((n2, n2), complex)
    out = normalize_flat(r, xbar, box2, norm="phi", response="flat")
    ok = out != 0
    assert np.allclose((out * flat_response()(r, n2, box2, 0.5))[ok], 1.0)
    with pytest.raises(ValueError, match="response must be"):
        normalize_flat(a, xbar, box2, response="lattice")
    with pytest.raises(ValueError, match="dense"):
        flat_response(dense=-1)


def test_flat_response_shared(cmb, monkeypatch):
    """response="flat" computes the flat-sky response of a reconstruction and lattice once for all calls, and does not keep the
    reconstruction."""
    import gc
    import weakref

    import hiphi
    from hiphi.flatsky import biases, flat_response, normalize_flat
    exp = hiphi.Experiment(delta_T=6.0, fwhm=1.4, lmin=30, lmax_T=300, lmax_P=300)
    r = hiphi.Reconstruction(exp, "T", Lmax=300, spec=cmb)
    calls, old = [], biases.FlatSkyBiases.response
    monkeypatch.setattr(biases.FlatSkyBiases, "response", lambda self, *a, **k: calls.append(1) or old(self, *a, **k))
    n, box = 64, np.radians(20.0)
    x = np.ones((n, n), complex)
    a = normalize_flat(r, x, box, response="flat")
    first = len(calls)
    b = normalize_flat(r, x, box, response="flat")
    assert first > 0 and len(calls) == first
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(a, normalize_flat(r, x, box, response=flat_response()))
    ref = weakref.ref(r)
    del r
    gc.collect()
    assert ref() is None


def test_oversampled_map(cmb):
    """A map with modes far above the band limits gives the estimate of the lattice of the modes used, and zero beyond."""
    import hiphi
    from hiphi.flatsky import gaussian_teb
    rec = hiphi.Reconstruction(hiphi.Experiment(delta_T=6.0, fwhm=1.4, lmin=30, lmax_T=120, lmax_P=100), "TEB", spec=cmb, Lmax=140)
    curl = hiphi.Reconstruction(rec.exp, "TEB", curl=True, spec=cmb, Lmax=140)
    dk = 6.0
    box = 2 * np.pi / dk
    m = 2 * int(140.5 / dk) + 1
    sel = np.r_[:(m + 1) // 2, -(m // 2):0]
    for n in (128, 129):
        d = gaussian_teb(rec.Ctot, n, box, rng=1)
        noise = np.random.default_rng(2).standard_normal((n, n))
        d = tuple(a + 1e-3 * np.fft.fft2(noise) for a in d)                       # (all modes, up to the Nyquist frequency)
        for r in (rec, [rec, curl]):
            big = np.atleast_3d(np.array(qe_flat(r, *d, box)).T).T
            small = np.atleast_3d(np.array(qe_flat(r, *(a[np.ix_(sel, sel)] for a in d), box)).T).T
            assert np.allclose(big[:, sel[:, None], sel], small, rtol=1e-11, atol=1e-13 * np.max(np.abs(small)))
            big[:, sel[:, None], sel] = 0
            assert not np.any(big)
    assert qe_flat(hiphi.Reconstruction(rec.exp, "T", spec=cmb, Lmax=140), d[0], None, None, box).shape == (129, 129)


def test_teb_maps():
    """teb_from_maps: the spin-2 field Q + iU of E and B modes, the round trip, and the same maps as FlatPixelNoise."""
    from hiphi.flatsky import gaussian_teb, maps_from_teb, teb_from_maps
    from hiphi.iterative import FlatPixelNoise
    C = np.zeros((70, 3, 3))                                                     # below the Nyquist frequency
    C[2:] = np.array([[2.0, 0.5, 0], [0.5, 1.0, 0], [0, 0, 0.3]])
    box = 1.3
    for n in (32, 33):
        d = gaussian_teb(C, n, box, rng=3)
        T, Q, U = maps_from_teb(*d, box)
        lx, ly = lgrid(n, box)
        X = -(d[1] + 1j * d[2]) * np.exp(2j * np.arctan2(ly, lx))
        assert np.allclose(np.fft.ifft2(X) * (n / box) ** 2, Q + 1j * U, atol=1e-12 * np.abs(Q).max())
        assert all(np.allclose(a, b, atol=1e-12 * np.abs(b).max()) for a, b in zip(teb_from_maps(T, Q, U, box), d))
        noise = FlatPixelNoise(n, box, 69, ninv_T=np.ones((n, n)), ninv_P=np.ones((n, n)), beam_T=np.ones(70), beam_P=np.ones(70))
        assert all(np.allclose(a, b, atol=1e-11 * np.abs(b).max()) for a, b in zip(noise.signal_to_data(np.array(d)), (T, Q, U)))
        assert teb_from_maps(None, Q, U, box)[0] is None and maps_from_teb(d[0], None, None, box)[1] is None
    with pytest.raises(ValueError, match="both Q and U"):
        teb_from_maps(T, Q, None, box)
    with pytest.raises(ValueError, match=r"\(n, n\)"):
        teb_from_maps(T[:-1], Q, U, box)


def test_annular_ranges():
    """annular_average raises for annuli beyond the end of the spectrum, and lmax cuts the modes of both functions."""
    from hiphi.flatsky import annular_average, annular_power
    n, box, edges = 64, 2 * np.pi / 5, [20, 80, 150]
    spec = 1.0 / (np.arange(121) + 10.0)
    with pytest.raises(ValueError, match="beyond the end of the spectrum at 120"):
        annular_average(spec, n, box, edges)
    lx, ly = lgrid(n, box)
    t = np.hypot(lx, ly) - 0.5
    a = np.where(t < 120.5, 1.0, 0.0) * box
    L, p = annular_power(a, box, edges)
    assert p[1] < 0.6
    L, p = annular_power(a, box, edges, lmax=120)
    assert np.allclose(p, 1) and L[1] < 120
    assert np.isclose(annular_average(spec, n, box, edges, lmax=120)[1],
                      np.interp(t, np.arange(121), spec)[(t >= 80) & (t < 120.5)].mean())
